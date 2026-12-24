"""Gauss-Newton / Levenberg-Marquardt optimizer for the finite-beta QI problems.

Residuals: the full QI mismatch vector, |B| on a grid (mirror ratio), the Mercier
profile surface by surface, and scalar limits. Jacobians are parallel finite
differences; four step lengths are tried per iteration.
"""
import argparse, glob, json, multiprocessing as mp, os, sys, time, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.optimize import minimize
import evaluator

LOGITS = [1.4435, 0.0, -1.0]


def _eval(a):
    return evaluator.evaluate(*a)


def main():
    p = argparse.ArgumentParser(); A = p.add_argument
    A("--init", required=True); A("--data", default="data/train-*.parquet"); A("--out", required=True)
    A("--m", type=int, default=4); A("--n", type=int, default=4); A("--p0", type=float)
    A("--aspect", type=float, default=11.85); A("--iota", type=float, default=0.232); A("--elong", type=float, default=6.8)
    A("--mirror", type=float, default=0.195); A("--gamma", type=float, default=0.009)
    A("--beta", type=float, default=0.0, help="target volume-averaged beta (0: keep pressure fixed)")
    A("--wmerc", type=float, default=0.0); A("--mmerc", type=float, default=0.02)
    A("--wgamma", type=float, default=0.0); A("--minutes", type=float, default=9)
    A("--workers", type=int, default=4); A("--fid", default="very_low_fidelity")
    A("--mu", type=float, default=10.0); A("--alpha", type=float, default=0.6); A("--h", type=float, default=0.02)
    a = p.parse_args(); t0 = time.time()
    if os.path.exists(a.init):
        d = json.load(open(a.init)); b = d.get("boundary", d); pr = d.get("pressure")
    else:
        import pandas as pd
        for f in sorted(glob.glob(a.data)):
            q = pd.read_parquet(f, columns=["plasma_config_id", "boundary.json"], filters=[("plasma_config_id", "==", a.init)])
            if len(q):
                b = json.loads(q["boundary.json"].iloc[0]); pr = None; break
    pr = pr or {"axis_pressure": 100.0, "gradient_logits": LOGITS}
    if a.p0: pr["axis_pressure"] = a.p0
    nfp = b["n_field_periods"]; m, n = a.m, a.n
    def fit(z):
        z = np.array(z); n0 = z.shape[1] // 2; o = np.zeros((m + 1, 2 * n + 1)); k = min(n, n0); q = min(m + 1, len(z))
        o[:q, n - k:n + k + 1] = z[:q, n0 - k:n0 + k + 1]; return o
    r0, z0 = fit(b["r_cos"]), fit(b["z_sin"]); z0 /= r0[0, n]; r0 /= r0[0, n]
    mask = np.ones_like(r0, bool); mask[0, :n + 1] = False; nb = 2 * mask.sum()
    M, N = np.meshgrid(np.arange(m + 1), np.arange(-n, n + 1), indexing="ij")
    sc = 0.05 * np.exp(-a.alpha * (np.maximum(M, abs(N)) - 1))[mask]
    free_p = a.beta > 0
    S = np.r_[sc, sc, [0.3] if free_p else []]; k = len(S)
    x = np.r_[r0[mask], z0[mask], [np.log(pr["axis_pressure"])] if free_p else []]

    def dj(x):
        r = np.zeros(mask.shape); z = np.zeros(mask.shape); r[0, n] = 1; r[mask] = x[:nb // 2]; z[mask] = x[nb // 2:nb]
        return json.dumps({"boundary": {"r_cos": r.tolist(), "z_sin": z.tolist(), "n_field_periods": nfp, "is_stellarator_symmetric": True},
                           "pressure": {"axis_pressure": float(np.exp(x[nb])) if free_p else pr["axis_pressure"], "gradient_logits": pr["gradient_logits"]}})
    rr = (1 + a.mirror) / (1 - a.mirror); wB2 = 60. ** 2 / 10
    wc = np.array([300., 300., 30., 200. if free_p else 0., 20. * a.wgamma])

    def viol(c):  # scalar limits, normalised
        return np.maximum(0, np.array([c[0] / a.aspect - 1, 1 - c[1] / a.iota, c[2] / a.elong - 1,
                                       1 - c[3] / max(a.beta, 1e-9), np.log(max(c[4], 1e-9) / a.gamma)]))
    # Mercier values span decades, so work with asinh(D / 0.1)
    tm = lambda D: np.arcsinh((D - a.mmerc) / 0.1)

    def hinge(B, lo): return np.maximum(0, B - rr * lo), np.maximum(0, lo - B)
    def cost(o):
        if o is None: return np.inf
        hB = min(sum((h ** 2).sum() for h in hinge(o["B"], l)) for l in np.linspace(o["B"].min(), 1, 80))
        return (.5e4 * float((o["r"].astype(float) ** 2).sum()) + .5 * wB2 * hB + .5 * ((wc * viol(o["c"])) ** 2).sum()
                + .5 * a.wmerc * (np.maximum(0, -tm(o["mercier"])) ** 2).sum())

    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("forkserver")) as ex:
        run = lambda xs: list(ex.map(_eval, [(dj(y), a.fid, a.wgamma > 0) for y in xs]))
        cur = run([x])[0]; mu = a.mu; it = 0
        if cur is None: raise SystemExit("seed does not converge")
        def show(tag):
            c = cur["c"]; B = cur["B"]
            print(f"{tag} t={time.time()-t0:4.0f} cost={cost(cur):.5g} lqi={np.log10((cur['r'].astype(float)**2).sum()):.3f} "
                  f"mir={(B.max()-B.min())/(B.max()+B.min()):.4f} A={c[0]:.2f} iota={c[1]:.4f} el={c[2]:.2f} beta={c[3]:.4f} "
                  f"gam={c[4]:.4f} pk={c[5]:.2f} well={c[6]:.3f} L={c[7]:.2f} mercmin={cur['mercier'].min():.3f} mu={mu:.0e}", flush=True)
        show("  0")
        while (time.time() - t0) / 60 < a.minutes:
            Jr = np.zeros((k, cur["r"].size), np.float32); JB = np.zeros((cur["B"].size, k))
            Jc = np.zeros((8, k)); Jm = np.zeros((len(cur["mercier"]), k)); bad = 0
            for i, o in enumerate(ex.map(_eval, [(dj(x + a.h * S[j] * np.eye(k)[j]), a.fid, a.wgamma > 0) for j in range(k)])):
                if o is None: bad += 1; continue
                Jr[i] = (o["r"] - cur["r"]) / a.h; JB[:, i] = (o["B"] - cur["B"]) / a.h
                Jc[:, i] = (o["c"] - cur["c"]) / a.h; Jm[:, i] = (tm(o["mercier"]) - tm(cur["mercier"])) / a.h
            G = (Jr @ Jr.T).astype(float) * 1e4; g = (Jr @ cur["r"]).astype(float) * 1e4
            lg = np.log(max(cur["c"][4], 1e-9)); m0 = tm(cur["mercier"])

            def model(v, mu):
                u, lo = v[:k], v[k]; hh, hl = hinge(cur["B"] + JB @ u, lo); c = cur["c"] + Jc @ u
                dl = Jc[4] / max(cur["c"][4], 1e-9); c[4] = np.exp(min(lg + dl @ u, 5)); vc = viol(c)
                D = np.vstack([Jc[0] / a.aspect, -Jc[1] / a.iota, Jc[2] / a.elong, -Jc[3] / max(a.beta, 1e-9), dl])
                hm = np.maximum(0, -(m0 + Jm @ u))
                f = g @ u + .5 * u @ G @ u + .5 * wB2 * ((hh ** 2).sum() + (hl ** 2).sum()) + .5 * ((wc * vc) ** 2).sum() + .5 * a.wmerc * (hm ** 2).sum() + .5 * mu * u @ u
                gu = g + G @ u + wB2 * (JB.T @ (hh - hl)) + D.T @ (wc ** 2 * vc) - a.wmerc * (Jm.T @ hm) + mu * u
                return f, np.r_[gu, wB2 * (-rr * hh.sum() + hl.sum())]
            ok = False
            for _ in range(3):
                mus = [mu * .03, mu * .2, mu, mu * 8]
                us = [minimize(model, np.r_[np.zeros(k), .8], args=(z,), jac=True, method="L-BFGS-B", options={"maxiter": 3000, "maxfun": 4000}).x[:k] for z in mus]
                rs = run([x + S * u for u in us]); cs = [cost(o) for o in rs]; j = int(np.argmin(cs))
                if cs[j] < cost(cur) * (1 - 1e-4):
                    ok = True; x = x + S * us[j]; cur = rs[j]; mu = max(mus[j], 1e-4); break
                mu *= 200
            it += 1; show(f"{it:3d}" + (f" bad={bad}" if bad else ""))
            with open(a.out, "w") as f: f.write(dj(x))
            if not ok: print("stalled"); break
    print("done")


if __name__ == "__main__":
    main()
