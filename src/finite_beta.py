"""Optimize the ConStellaration finite-beta problems with exact (adjoint) gradients.

Augmented Lagrangian with a Levenberg-Marquardt style inner step: the few constraint
groups are linearised with one Jacobian per iteration (about 15 s on one core), the
step comes from a small smooth model problem, and VMEC++ is called again only to
accept or reject it. Checkpoints are written after every accepted step.
"""
import argparse, glob, json, os, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import jax, jax.numpy as jnp, vmecpp
from scipy.optimize import minimize
from constellaration import differentiable_forward_model as dfm
from constellaration import forward_model as fm, initial_guess, problems
from constellaration.geometry.surface_rz_fourier import SurfaceRZFourier
from constellaration.mhd import pressure_profile as pp, vmec_settings as vs
from constellaration.omnigeneity import qi

LOGITS = (1.4435, 0.0, -1.0)  # beta peaking near 3
T = 1e-3


def load_design(init, p0, data, m, n):
    if init == "nae5":
        b = initial_guess.generate_nae(aspect_ratio=12, max_elongation=7, rotational_transform=1.0,
                                       mirror_ratio=0.2, n_field_periods=5,
                                       max_poloidal_mode=2, max_toroidal_mode=2)
    elif os.path.exists(init):
        d = problems.Design.model_validate_json(open(init).read())
        return resize(d.boundary, m, n), d.pressure
    else:  # plasma_config_id in the public dataset
        import pandas as pd
        for f in sorted(glob.glob(data)):
            q = pd.read_parquet(f, columns=["plasma_config_id", "boundary.json"],
                                filters=[("plasma_config_id", "==", init)])
            if len(q):
                b = SurfaceRZFourier.model_validate_json(q["boundary.json"].iloc[0]); break
        else:
            raise SystemExit("seed not found")
    return resize(b, m, n), pp.IntegratedBernsteinProfile(axis_pressure=p0, gradient_logits=LOGITS)


def resize(b, m, n):
    r0, z0 = np.asarray(b.r_cos), np.asarray(b.z_sin); n0 = (r0.shape[1] - 1) // 2
    r, z = np.zeros((m + 1, 2 * n + 1)), np.zeros((m + 1, 2 * n + 1))
    k = min(n, n0); q = min(m + 1, r0.shape[0])
    r[:q, n - k:n + k + 1] = r0[:q, n0 - k:n0 + k + 1]
    z[:q, n - k:n + k + 1] = z0[:q, n0 - k:n0 + k + 1]
    return SurfaceRZFourier(r_cos=r / r[0, n], z_sin=z / r[0, n], n_field_periods=b.n_field_periods,
                            is_stellarator_symmetric=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--init", required=True, help="nae5, a dataset plasma_config_id, or a design json")
    p.add_argument("--data", default="data/train-*.parquet")
    p.add_argument("--problem", choices=["max_beta", "simple_to_build"], default="max_beta")
    p.add_argument("--p0", type=float, default=15000)
    p.add_argument("--m", type=int, default=4); p.add_argument("--n", type=int, default=4)
    p.add_argument("--fid", default="very_low_fidelity")
    p.add_argument("--minutes", type=float, default=20)
    p.add_argument("--margin", type=float, default=0.01)
    p.add_argument("--rho", type=float, default=10)
    p.add_argument("--alpha", type=float, default=0.8, help="spectral damping of the step")
    p.add_argument("--out", required=True)
    p.add_argument("--debug", action="store_true")
    p.add_argument("--mu", type=float, default=1.0)
    a = p.parse_args(); t0 = time.time()
    prob = (problems.MaximumBetaQIStellarator if a.problem == "max_beta"
            else problems.SimpleToBuildFiniteBetaQIStellarator)()
    b0, pr0 = load_design(a.init, a.p0, a.data, a.m, a.n); m, n = a.m, a.n
    mask = np.ones((m + 1, 2 * n + 1), bool); mask[0, :n + 1] = False
    M, N = np.meshgrid(np.arange(m + 1), np.arange(-n, n + 1), indexing="ij")
    sc = 0.05 * np.exp(-a.alpha * (np.maximum(M, abs(N)) - 1))[mask]
    S = np.r_[sc, sc, 0.3, 0.5 * np.ones(len(pr0.gradient_logits))]; k = mask.sum()
    ix = np.nonzero(mask)

    def design(x, xp=jnp):
        z = jnp.zeros(mask.shape)
        r = z.at[0, n].set(1.0).at[ix].set(x[:k]); zz = z.at[ix].set(x[k:2 * k])
        b = b0.model_copy(update={"r_cos": r, "z_sin": zz})
        pr = pr0.model_copy(update={"axis_pressure": 1e4 * jnp.exp(x[2 * k]),
                                    "gradient_logits": tuple(x[2 * k + 1 + i] for i in range(len(pr0.gradient_logits)))})
        return problems.Design.model_construct(boundary=b, pressure=pr)

    def concrete(x):
        r = np.zeros(mask.shape); z = np.zeros(mask.shape); r[0, n] = 1
        r[ix] = x[:k]; z[ix] = x[k:2 * k]
        return problems.Design(
            boundary=SurfaceRZFourier(r_cos=r, z_sin=z, n_field_periods=b0.n_field_periods, is_stellarator_symmetric=True),
            pressure=pp.IntegratedBernsteinProfile(axis_pressure=float(1e4 * np.exp(x[2 * k])),
                                                   gradient_logits=tuple(map(float, x[2 * k + 1:]))))

    x = np.r_[np.asarray(b0.r_cos)[mask], np.asarray(b0.z_sin)[mask],
              np.log(pr0.axis_pressure / 1e4), pr0.gradient_logits]
    st = prob._with_required_metrics(fm.ConstellarationSettings(
        qi_settings=qi.QISettings(), turbulent_settings=None,
        vmec_preset_settings=vs.VmecPresetSettings(fidelity=a.fid)))
    ctx = vmecpp.enable_x64(True); ctx.__enter__()
    model = dfm.make_forward_model(concrete(x), st)

    def out(x):
        """objective (to maximise) followed by constraint residuals (<= 0 is feasible)"""
        q = model(design(x)); leg = prob._normalized_qi_constraints(q, jnp)
        mer = jnp.asarray(q.normalized_mercier_profile); f = prob._first_mercier_surface(len(mer) + 2)
        sm = T * jax.nn.logsumexp(-mer[f - 1:] / T)
        # the residual's square root is a norm, which linearises better than its log
        leg = leg.at[2].set(0.3 * (jnp.sqrt(q.qi / 1e-4) - 1))
        c = [*leg, 0.3 * jnp.arcsinh((sm + 0.002) / 0.3), 0.5 * jnp.log(q.mean_nemov_gamma_c / 0.01)]
        beta = q.volume_averaged_beta
        if a.problem == "max_beta":
            obj = 10 * beta
        else:
            obj = q.minimum_normalized_magnetic_gradient_scale_length / 10
            pk = q.beta_peaking_factor
            c += [(0.03 - beta) / 0.03, (2.9 - pk) / 3, (pk - 3.1) / 3]
        return jnp.stack([obj, *c]), beta

    jac = jax.jacrev(out, has_aux=True)
    def ev(x):
        try:
            y, beta = out(jnp.asarray(x)); y = np.asarray(y)
            return (y, float(beta)) if np.all(np.isfinite(y)) else None
        except Exception:
            return None

    lam = None; rho = a.rho; mu = a.mu
    AL = lambda y, lam: -y[0] + ((np.maximum(0, lam + rho * (y[1:] + a.margin)) ** 2 - lam ** 2).sum()) / (2 * rho)
    cur = ev(x)
    if cur is None:
        raise SystemExit("seed does not converge")
    y, beta = cur; lam = np.zeros(len(y) - 1); it = 0; since = 0
    best = None
    while (time.time() - t0) / 60 < a.minutes:
        try:
            J = np.asarray(jac(jnp.asarray(x))[0]) * S
        except Exception as e:
            print("jac failed", repr(e)[:100], flush=True); break
        J = np.nan_to_num(J); ok = False
        for _ in range(7):
            def q(u):
                l = y + J @ u; v = np.maximum(0, lam + rho * (l[1:] + a.margin))
                return (-l[0] + (v ** 2).sum() / (2 * rho) + mu / 2 * u @ u, -J[0] + J[1:].T @ v + mu * u)
            u = minimize(q, np.zeros(len(x)), jac=True, method="L-BFGS-B", options={"maxiter": 400}).x
            pred = AL(y, lam) - (q(u)[0] + (lam * 0).sum() - (lam ** 2).sum() / (2 * rho))
            new = ev(x + S * u)
            if a.debug:
                lin = y + J @ u
                print(f'   |u|={np.linalg.norm(u):.3f} mu={mu:.2g} lin', np.round(lin - y, 3).tolist(), 'act', None if new is None else np.round(new[0] - y, 3).tolist(), flush=True)
            act = AL(y, lam) - AL(new[0], lam) if new else -np.inf
            if act > 0.05 * pred and act > 0:
                ok = True; x = x + S * u; y, beta = new
                mu *= 0.35 if act > 0.6 * pred else 1.0
                break
            mu *= 5
        it += 1; since += 1; viol = float(np.maximum(y[1:], 0).max())
        print(f"{it:3d} t={time.time()-t0:5.0f} obj={y[0]:.4f} beta={beta:.4f} viol={viol:.4f} "
              f"c={np.round(y[1:],3).tolist()} mu={mu:.2g} ok={ok}", flush=True)
        with open(a.out, "w") as f:
            f.write(concrete(x).model_dump_json())
        if viol <= 0 and (best is None or y[0] > best):
            best = y[0]
            with open(a.out.replace(".json", ".feasible.json"), "w") as f:
                f.write(concrete(x).model_dump_json())
        if since >= 4 or not ok:  # multiplier update
            lam = np.maximum(0, lam + rho * (y[1:] + a.margin)); since = 0
            if not ok:
                mu = min(max(mu * 1e-3, 1e-3), 10.0)
    print("done", flush=True)


if __name__ == "__main__":
    main()
