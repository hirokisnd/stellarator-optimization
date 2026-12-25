"""One design -> vectors that are smooth in the shape, for Gauss-Newton optimization.

Uses the development version of constellaration (commit 8c54bed), which defines the
finite-beta problems.
"""
import inspect, os, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
warnings.filterwarnings("ignore")
import numpy as np

_cache = {}
# Gamma_c needs 51 surfaces: with 31 it was 10 times too small on a converged shape
RADIAL = (15, 31, 51)
RADIAL_SCORER = (25, 51, 99)  # with res=10: what the scorer solves


def _tools():
    if _cache:
        return _cache
    import jax, jax.numpy as jnp, vmecpp
    from constellaration.omnigeneity import qi
    # Same squash-stretch-shuffle residual as the scorer, returning the pointwise
    # mismatch instead of its mean square.
    src = inspect.getsource(qi._well_residual)
    old = "return jnp.mean((target - original) ** 2)"
    assert src.count(old) == 1, "constellaration changed; update evaluator.py"
    src = src.replace(old, "return (target - original) / jnp.sqrt(target.size)")
    # Equal field-line weights and wider level crossings: nearly the same value, but
    # far more consistent slopes. The scorer's own QI value is reported next to it.
    for u, v in (("weights = 1 / (change + 1e-6)", "weights = jnp.ones_like(change)"), ("/ 0.002)", "/ 0.01)"),
                 # near QI many maxima of |B| tie, so the global extrema have a kink there
                 ("field_min = field.min()", "field_min = field.min(axis=-1).mean()"),
                 ("(field.max() - field_min)", "(field.max(axis=-1).mean() - field_min)")):
        assert src.count(u) == 1, "constellaration changed; update evaluator.py"
        src = src.replace(u, v)
    ns = dict(vars(qi)); exec(src, ns)
    well = ns["_well_residual"]; q = qi.QISettings()

    @jax.jit
    def residual(bmnc, iota, xm, xn, nfp, flip):
        x = jnp.linspace(0, 1, q.n_toroidal_points); phi = x * 2 * jnp.pi / nfp
        alpha = jnp.linspace(0, 2 * jnp.pi, q.n_field_lines)
        pol = alpha[:, None] * xm
        tor = phi[:, None] * (iota * xm - xn) - jnp.where(flip, jnp.pi / nfp, 0) * xn
        f = (jnp.cos(pol) * bmnc) @ jnp.cos(tor).T - (jnp.sin(pol) * bmnc) @ jnp.sin(tor).T
        args = jnp.linspace(0, 1, q.n_field_contours), x, jnp.linspace(0, 1, q.n_output_toroidal_points)
        # Uneven well tops and bottoms across field lines: the scorer normalises with the
        # global extrema, so penalise the spread explicitly (smooth stand-in for the max).
        top, bot = f.max(axis=-1), f.min(axis=-1); w = (top.mean() - bot.mean()) * jnp.sqrt(top.size)
        spread = 2 * jnp.concatenate((top - top.mean(), bot - bot.mean())) / w
        return jnp.concatenate((well(f, *args).ravel(), spread)), qi._well_residual(f, *args)
    _cache.update(jax=jax, jnp=jnp, vmecpp=vmecpp, residual=residual, tr={})
    return _cache


def _solve(d, vset, base):
    """VMEC++ solve, hot-restarted from the solution of `base` (a design JSON) if given.

    Restarting is faster and survives small shape changes that a cold start does not.
    """
    import vmecpp
    from constellaration.mhd import ideal_mhd_parameters_utils as iu, vmec_utils as vu
    from constellaration import problems
    ind = lambda q, steps: vu.build_vmecpp_indata(iu.design_to_ideal_mhd_parameters(q), q.boundary,
                                                  vset.model_copy(update={"multigrid_steps": steps}))
    steps = vset.multigrid_steps; last = steps[-1:]
    if base is None:
        return vmecpp.run(ind(d, steps), verbose=False, max_threads=1)
    slot = _hot.setdefault((vset.n_poloidal_modes, vset.max_toroidal_mode, last[0].n_flux_surfaces), {})  # one per resolution
    if slot.get("key") != base:
        q = problems.Design.model_validate_json(base); old = slot.get("out"); out = None
        if old is not None:
            try:
                out = vmecpp.run(ind(q, last), verbose=False, max_threads=1, restart_from=old)
            except Exception:
                out = None
        if out is None:
            out = vmecpp.run(ind(q, steps), verbose=False, max_threads=1)
        slot.update(key=base, out=out)
    if d.model_dump_json() == problems.Design.model_validate_json(base).model_dump_json():
        return slot["out"]
    return vmecpp.run(ind(d, last), verbose=False, max_threads=1, restart_from=slot["out"])


_hot = {}


def evaluate(design_json, fid="very_low_fidelity", gamma=True, times=None, base=None, res=0):
    """Return dict(r, B, c, mercier) or None if the equilibrium does not converge.

    r: smoothed QI residual vector, sum(r**2) is close to qi;  B: |B|/mean on the edge;
    c: aspect, |iota|/nfp, elongation, beta, gamma_c, peaking, well, L_gradB,
       smallest and largest |iota|/nfp over the profile, the scorer's qi;
    res: smallest number of VMEC modes to use (the scorer uses 10, which matters for
    the Mercier profile: isolated spikes appear at different surfaces at other resolutions);
    mercier: normalised profile on the surfaces the scorer keeps (s >= 0.1).
    """
    import time
    T = _tools(); jnp = T["jnp"]
    from constellaration import forward_model as fm, problems
    from constellaration.mhd import (geometry_utils as gu, ideal_mhd_parameters_utils as iu,
                                     magnetics_utils as mu, vmec_settings as vs, vmec_utils as vu)
    from constellaration.geometry import surface_utils as su
    import compat; compat.apply()
    P = problems.MaximumBetaQIStellarator()
    t = [time.time()]
    try:
        d = problems.Design.model_validate_json(design_json)
        s = P._with_required_metrics(fm.ConstellarationSettings(
            turbulent_settings=None, vmec_preset_settings=vs.VmecPresetSettings(fidelity=fid)))
        vset = vs.create_vmec_settings_from_preset(d.boundary, s.vmec_preset_settings)
        if fid == "very_low_fidelity":  # tighter and faster than the preset: finite differences need it
            # resolution from the array shape, not the largest nonzero mode, so that
            # perturbing a zero coefficient keeps the hot restart valid
            mp = max(res, d.boundary.n_poloidal_modes + 1); nt_ = max(res, d.boundary.max_toroidal_mode + 2)
            gt, gz = su.n_poloidal_toroidal_points_to_satisfy_nyquist_criterion(mp, nt_)
            vset = vset.model_copy(update={"n_poloidal_modes": mp, "max_toroidal_mode": nt_,
                                           "n_poloidal_grid_points": gt, "n_toroidal_grid_points": gz,
                                           "multigrid_steps": [
                vs.VmecMultiGridStep(n_flux_surfaces=k, force_tolerance=1e-15, n_max_iterations=20000 if res else 8000) for k in (RADIAL_SCORER if res else RADIAL)]})
        eq = vu.vmecppwout_from_wout(_solve(d, vset, base).wout)
        t.append(time.time())
        key = (eq.nfp, eq.ns, eq.mpol, eq.ntor)
        with T["vmecpp"].enable_x64(True):
            if key not in T["tr"]:
                T["tr"][key] = (fm._prepare_boozer_spectrum(eq, s.boozer_preset_settings), fm._prepare_gamma_c(eq, s))
            spec, gam = T["tr"][key]; sp = spec(eq); t.append(time.time())
            r, q_true = T["residual"](sp.bmnc_b[:, 0], sp.iota[0], sp.xm_b, sp.xn_b, eq.nfp, eq.bmnc[1, 1] < 0); r = np.asarray(r).ravel()
            t.append(time.time())
            g = float(jnp.mean(gam(eq))) if gamma else 0.0
            t.append(time.time())
            nt, nz = su.n_poloidal_toroidal_points_to_satisfy_nyquist_criterion(eq.mpol, eq.ntor)
            grid = su.make_theta_phi_grid(n_theta=2 * (nt - 1), n_phi=4 * (nz - 1), phi_upper_bound=2 * np.pi / eq.nfp)
            L = float(mu.minimum_normalized_magnetic_gradient_scale_length(eq, grid)) * eq.nfp
            pk = mu.beta_peaking_factor(eq)
            c = np.array([eq.aspect, abs(eq.iotaf[-1]) / eq.nfp, float(gu.max_elongation(eq, nt, nz)),
                          eq.betatotal, g, float(pk) if pk is not None else 0, float(mu.vacuum_well(eq)), L, abs(eq.iotaf).min() / eq.nfp, abs(eq.iotaf).max() / eq.nfp, float(q_true)])
            mer = np.asarray(mu.normalized_mercier_profile(eq)); mer = mer[P._first_mercier_surface(len(mer) + 2) - 1:]
        th = np.linspace(0, 2 * np.pi, 24, endpoint=False)[:, None, None]
        ph = np.linspace(0, np.pi / eq.nfp, 20)[None, :, None]
        bm = np.asarray(eq.bmnc); bm = bm if bm.shape[0] == len(eq.xm_nyq) else bm.T
        B = (np.cos(th * eq.xm_nyq - ph * eq.xn_nyq) @ (1.5 * bm[:, -1] - .5 * bm[:, -2])).ravel()
        t.append(time.time())
        if times is not None:
            times[:] = np.diff(t).tolist()
        if not all(np.isfinite(v).all() for v in (r, B, c, mer)):
            return None
        return dict(r=r.astype(np.float32), B=B / B.mean(), c=c, mercier=mer)
    except Exception as e:
        if times is not None:
            times[:] = [repr(e)[:300]]
        return None
