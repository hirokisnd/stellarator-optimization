"""Sequential linear programming for the ConStellaration simple-to-build QI problem.

The score is a minimum over the plasma surface, so plain gradients of it are
non-smooth. Here every surface point is linearised separately and each step solves
a small max-min linear program with the constraints linearised alongside.
"""
import argparse, json, os, time, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np
from scipy.optimize import linprog


MIRROR = 3  # index of the mirror-ratio constraint


def make_boundary(x, m, n, nfp):
    from constellaration.geometry.surface_rz_fourier import SurfaceRZFourier
    r = np.zeros((m + 1, 2 * n + 1)); z = np.zeros_like(r)
    mask = free_mask(m, n)
    r[0, n] = 1.0
    k = mask.sum()
    r[mask] = x[:k]
    z[mask] = x[k:]
    return SurfaceRZFourier(r_cos=r, z_sin=z, n_field_periods=nfp,
                            is_stellarator_symmetric=True)


def free_mask(m, n):
    mask = np.ones((m + 1, 2 * n + 1), bool)
    mask[0, : n + 1] = False  # R00 fixed at 1, no redundant m=0 modes
    return mask


def to_x(boundary, m, n):
    r0, z0 = np.asarray(boundary.r_cos), np.asarray(boundary.z_sin)
    n0 = (r0.shape[1] - 1) // 2
    r = np.zeros((m + 1, 2 * n + 1)); z = np.zeros_like(r)
    for i in range(min(m + 1, r0.shape[0])):
        for j in range(-min(n, n0), min(n, n0) + 1):
            r[i, n + j] = r0[i, n0 + j]; z[i, n + j] = z0[i, n0 + j]
    mask = free_mask(m, n)
    s = r[0, n]
    return np.concatenate([r[mask], z[mask]]) / s


def scales(m, n, alpha):
    M, N = np.meshgrid(np.arange(m + 1), np.arange(-n, n + 1), indexing="ij")
    s = np.exp(-alpha * np.maximum(M, abs(N)))[free_mask(m, n)]
    s = s / np.exp(-alpha)
    return np.concatenate([s, s])


def evaluate(args):
    x, m, n, nfp, fid = args
    from constellaration import forward_model as fm
    from constellaration.geometry import surface_utils as su
    from constellaration.mhd import magnetics_utils as mu, vmec_settings as vs
    try:
        s = fm.ConstellarationSettings(
            vmec_preset_settings=vs.VmecPresetSettings(fidelity=fid),
            turbulent_settings=None)
        met, eq = fm.forward_model(make_boundary(x, m, n, nfp), settings=s)
        nt, nz = 24, 24
        grid = su.make_theta_phi_grid(n_theta=nt, n_phi=nz,
                                      phi_upper_bound=np.pi / nfp, include_endpoints=True)
        L = np.asarray(mu.normalized_magnetic_gradient_scale_length(eq, grid)).ravel() * nfp
        # |B| on the surface, so the mirror ratio (max vs min) can be linearised pointwise
        t = grid[..., 0].ravel()[:, None]; ph = grid[..., 1].ravel()[:, None]
        bm = np.asarray(eq.bmnc); bm = bm if bm.shape[0] == len(eq.xm_nyq) else bm.T
        B = np.cos(t * eq.xm_nyq - ph * eq.xn_nyq) @ (1.5 * bm[:, -1] - 0.5 * bm[:, -2])
        c = np.array([met.aspect_ratio / 10 - 1,
                      1 - abs(met.edge_rotational_transform_over_n_field_periods) / .25,
                      (np.log10(met.qi) + 4) / 4,
                      met.edge_magnetic_mirror_ratio / .2 - 1,
                      met.max_elongation / 5 - 1])
        if not (np.all(np.isfinite(L)) and np.all(np.isfinite(c))):
            return None
        return np.r_[L, B / B.mean()], c, met.minimum_normalized_magnetic_gradient_scale_length
    except Exception:
        return None


def merit(res, w, tol):
    if res is None:
        return -np.inf
    _, c, true = res
    return true - w * np.maximum(c - tol, 0).sum()


def step(V, J, c, A, delta, w, tol):
    """max t - w*sum(s) over the step d, with every surface point linearised.

    L_i + J_i d >= t;  lo <= B_i + JB_i d <= hi with (hi-lo)/(hi+lo) <= mirror limit;
    remaining constraints c + A d <= tol + s;  |d| <= delta.
    """
    k = J.shape[1]; q = len(c); half = len(V) // 2
    L, B, JL, JB = V[:half], V[half:], J[:half], J[half:]
    # variables: d (k), t, lo, hi, s (q)
    nv = k + 3 + q; rows = []; rhs = []
    def add(D, col, h):
        M = np.zeros((D.shape[0], nv)); M[:, :k] = D
        for j, v in col.items():
            M[:, j] = v
        rows.append(M); rhs.append(h)
    a = np.argsort(L)[:200]
    add(-JL[a], {k: 1}, L[a])
    a = np.argsort(B)
    add(JB[a[-150:]], {k + 2: -1}, -B[a[-150:]])
    add(-JB[a[:150]], {k + 1: 1}, B[a[:150]])
    for i in range(q):
        if i == MIRROR:
            # (hi-lo) - r (hi+lo) <= slack, offset matches the scorer's own value
            r = 0.2 * (1 + tol)
            off = 2 * 0.2 * (c[i] + 1) - ((B.max() - B.min()) - 0.0)
            off = 0.0 if abs(off) > 0.05 else off
            add(np.zeros((1, k)), {k + 2: 1 - r, k + 1: -(1 + r), k + 3 + i: -0.4}, np.array([-off]))
        else:
            add(A[i:i + 1], {k + 3 + i: -1}, np.array([tol - c[i]]))
    cost = np.r_[np.zeros(k), -1.0, 0, 0, w * np.ones(q)]
    sol = linprog(cost, A_ub=np.vstack(rows), b_ub=np.concatenate(rhs),
                  bounds=[(-delta, delta)] * k + [(None, None)] * 3 + [(0, None)] * q,
                  method="highs")
    return sol.x[:k] if sol.status == 0 else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--init", required=True, help="nae, ell, or a boundary/checkpoint json")
    p.add_argument("--nfp", type=int, default=3)
    p.add_argument("--m", type=int, default=2)
    p.add_argument("--n", type=int, default=2)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--minutes", type=float, default=9)
    p.add_argument("--delta", type=float, default=0.02)
    p.add_argument("--weight", type=float, default=20)
    p.add_argument("--tol", type=float, default=0.005)
    p.add_argument("--fid", default="low_fidelity")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from constellaration import initial_guess as ig
    from constellaration.geometry.surface_rz_fourier import SurfaceRZFourier
    t0 = time.time()
    if a.init == "nae":
        b = ig.generate_nae(aspect_ratio=10, max_elongation=5., rotational_transform=.25 * a.nfp,
                            mirror_ratio=.2, n_field_periods=a.nfp, max_poloidal_mode=1, max_toroidal_mode=1)
    elif a.init == "ell":
        b = ig.generate_rotating_ellipse(aspect_ratio=10, elongation=3,
                                         rotational_transform=.25 * a.nfp, n_field_periods=a.nfp)
    else:
        b = SurfaceRZFourier.model_validate(json.load(open(a.init)))
    x = to_x(b, a.m, a.n); nfp = b.n_field_periods
    S = scales(a.m, a.n, 0.7); delta = a.delta; h = 2e-4
    ctx = mp.get_context("forkserver"); ev = 0
    with ProcessPoolExecutor(a.workers, mp_context=ctx) as ex:
        run = lambda xs: list(ex.map(evaluate, [(y, a.m, a.n, nfp, a.fid) for y in xs]))
        cur = run([x])[0]; ev += 1
        if cur is None:
            raise SystemExit("initial shape does not converge")
        for it in range(a.iters):
            if (time.time() - t0) / 60 > a.minutes or delta < 2e-4:
                break
            pts = run([x + h * S[i] * np.eye(len(x))[i] for i in range(len(x))]); ev += len(x)
            J = np.zeros((len(cur[0]), len(x))); A = np.zeros((5, len(x)))
            for i, r in enumerate(pts):
                if r is not None:
                    J[:, i] = (r[0] - cur[0]) / h; A[:, i] = (r[1] - cur[1]) / h
            while delta >= 2e-4:
                ds = [delta * f for f in (2, 1, .5, .25)]
                cand = [step(cur[0], J, cur[1], A, d, a.weight, a.tol) for d in ds]
                xs = [x + S * c if c is not None else x for c in cand]
                rs = run(xs); ev += len(xs)
                ms = [merit(r, a.weight, a.tol) for r in rs]
                b_ = int(np.argmax(ms))
                if ms[b_] > merit(cur, a.weight, a.tol) + 1e-4:
                    x, cur, delta = xs[b_], rs[b_], ds[b_]
                    break
                delta /= 8
            print(f"{it:3d} ev={ev} t={time.time()-t0:.0f}s L={cur[2]:.3f} "
                  f"viol={np.round(cur[1],3)} delta={delta:.4f}", flush=True)
            with open(a.out, "w") as f:
                f.write(make_boundary(x, a.m, a.n, nfp).model_dump_json())


if __name__ == "__main__":
    main()
