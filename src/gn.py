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
import spikes

LOGITS = [1.4435, 0.0, -1.0]


def _eval(a):
    os_ = []
    for res in a[4]:  # several resolutions: every limit has to hold at each of them
        os_.append(evaluator.evaluate(a[0], a[1], a[2], base=a[3], res=res))
        if os_[-1] is None: return None
    if len(os_) == 1: return os_[0]
    C = np.array([o["c"] for o in os_]); c = C.max(0)
    c[[1, 5, 6, 7, 8]] = C[:, [1, 5, 6, 7, 8]].min(0); c[3] = C[:, 3].mean()
    return dict(r=np.concatenate([o["r"] for o in os_]) / np.sqrt(len(os_)).astype(np.float32), B=os_[-1]["B"], c=c,
                mercier=np.concatenate([o["mercier"] for o in os_]))


def main():
    p = argparse.ArgumentParser(); A = p.add_argument
    A("--init", required=True); A("--data", default="data/train-*.parquet"); A("--out", required=True)
    A("--m", type=int, default=4); A("--n", type=int, default=4); A("--p0", type=float)
    A("--aspect", type=float, default=11.85); A("--iota", type=float, default=0.232); A("--elong", type=float, default=6.8)
    A("--mirror", type=float, default=0.195); A("--gamma", type=float, default=0.009)
    A("--beta", type=float, default=0.0, help="target volume-averaged beta (0: keep pressure fixed)")
    A("--ilo", type=float, default=0.0, help="keep the whole |iota|/nfp profile above this"); A("--ihi", type=float, default=9.0)
    A("--wmerc", type=float, default=0.0); A("--mmerc", type=float, default=0.02)
    A("--wgamma", type=float, default=0.0); A("--wqi", type=float, default=1.0); A("--lmin", type=float, default=0.0, help="floor on L_gradB; avoids sharp edges")
    A("--wspec", type=float, default=0.0, help="damping of high Fourier modes, keeps cold VMEC starts healthy")
    A("--minutes", type=float, default=9)
    A("--workers", type=int, default=4); A("--fid", default="very_low_fidelity")
    A("--mu", type=float, default=10.0); A("--debug", action="store_true"); A("--alpha", type=float, default=0.6); A("--h", type=float, default=0.02)
    A("--res", type=int, nargs="+", default=[0], help="VMEC modes for the residual and trial steps (10 = scorer), several allowed; Jacobians stay at the cheap resolution")
    A("--jres", type=int, nargs="+", default=[0], help="VMEC modes for the Jacobian"); A("--reuse", type=int, default=0, help="steps between Jacobians (Broyden updates)"); A("--wmir", type=float, default=1.0); A("--wamp", type=float, default=0.0, help="weight on the amplitude of isolated Mercier spikes"); A("--jac", default="", help=".npz file to load the first Jacobian from, or to save Jacobians to")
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
    rr = (1 + a.mirror) / (1 - a.mirror); wB2 = 60. ** 2 / 10 * a.wmir
    wc = np.array([300., 300., 300., 200. if free_p else 0., 20. * a.wgamma, 20. if a.lmin else 0., 60. if a.ilo else 0., 200. if a.ihi < 9 else 0.])

    def viol(c):  # scalar limits, normalised
        return np.maximum(0, np.array([c[0] / a.aspect - 1, 1 - c[1] / a.iota, c[2] / a.elong - 1,
                                       1 - c[3] / max(a.beta, 1e-9), np.log(max(c[4], 1e-9) / a.gamma), 1 - c[7] / max(a.lmin, 1e-9),
                                       1 - c[8] / max(a.ilo, 1e-9), c[9] / a.ihi - 1]))
    # Mercier values span decades, so work with asinh(D / 0.1)
    # Isolated one-surface spikes appear where iota happens to sit on a high-order
    # rational; a tiny shape change moves them, so steps are judged on a running median.
    def parts(D): return np.split(np.asarray(D), max(1, len(D) // 88)) if len(D) >= 88 else [np.asarray(D)]
    def tm(D):
        return np.arcsinh((np.concatenate([spikes.split(p)[0] for p in parts(D)]) - a.mmerc) / 0.1)
    def amp(D):  # one spike amplitude per resolution (root sum of squares if there are several)
        return np.array([np.sqrt(sum(s[0] ** 2 for s in spikes.split(p)[1])) for p in parts(D)])
    def pa(v): return .5 * a.wamp * (np.maximum(0, v - .02) ** 2).sum()

    best = 0.0
    def feasible(o):
        c, B, D = o["c"], o["B"], o["mercier"]
        soft = -1e-3 * np.log(np.exp(-(D - D.min()) / 1e-3).sum()) + D.min()  # conservative soft minimum
        return (c[0] < 12 and c[1] >= .225 and c[2] <= 7 and c[4] < .01 and c[10] <= 1e-4
                and (B.max() - B.min()) / (B.max() + B.min()) <= .2 and soft > 0)
    mx = np.maximum(M, abs(N))[mask]; ws = a.wspec * np.r_[mx ** 4., mx ** 4., [0.] if free_p else []]

    # Violations saturate (scale MC): a resonance crossing a few surfaces must not veto
    # a step that improves everything else. Weights are refreshed every iteration.
    MC = 0.4
    def pm(t):
        h2 = np.maximum(0, -t) ** 2
        return (h2 / (1 + h2 / MC ** 2)).sum()

    def hinge(B, lo): return np.maximum(0, B - rr * lo), np.maximum(0, lo - B)
    def cost(o, y=None):
        if o is None: return np.inf
        hB = min(sum((h ** 2).sum() for h in hinge(o["B"], l)) for l in np.linspace(o["B"].min(), 1, 80))
        return (.5e4 * a.wqi * float((o["r"].astype(float) ** 2).sum()) + .5 * wB2 * hB + .5 * ((wc * viol(o["c"])) ** 2).sum()
                + .5 * a.wmerc * pm(tm(o["mercier"])) + pa(amp(o["mercier"]))
                + .5 * (ws * (x if y is None else y) ** 2).sum())

    def terms(r2, B, c, m):  # contribution of each group to the cost
        hB = min(sum((h ** 2).sum() for h in hinge(B, l)) for l in np.linspace(B.min(), 1, 80))
        return np.round([.5e4 * a.wqi * r2, .5 * wB2 * hB, .5 * ((wc * viol(c)) ** 2).sum(), .5 * a.wmerc * pm(m)], 3).tolist()

    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("forkserver")) as ex:
        run = lambda xs, res=a.res: list(ex.map(_eval, [(dj(y), a.fid, a.wgamma > 0, dj(x), res) for y in xs]))
        cur = run([x])[0]; mu = a.mu; it = 0
        if cur is None: raise SystemExit("seed does not converge")
        def show(tag):
            c = cur["c"]; B = cur["B"]
            print(f"{tag} t={time.time()-t0:4.0f} cost={cost(cur):.5g} lqi={np.log10(c[10]):.3f}(s{np.log10((cur['r'].astype(float)**2).sum()):.3f}) "
                  f"mir={(B.max()-B.min())/(B.max()+B.min()):.4f} A={c[0]:.2f} iota={c[1]:.4f}[{c[8]:.3f},{c[9]:.3f}] el={c[2]:.2f} beta={c[3]:.4f} "
                  f"gam={c[4]:.4f} pk={c[5]:.2f} well={c[6]:.3f} L={c[7]:.2f} merc={cur['mercier'].min():.2f}/{np.median(cur['mercier']):.3f}/{(cur['mercier']<0).sum()} mu={mu:.0e}", flush=True)
        show("  0")
        def jacobian():
            Jr = np.zeros((k, cur["r"].size // len(a.res)), np.float32); JB = np.zeros((cur["B"].size, k))
            Jc = np.zeros((11, k)); bad = 0
            ref = run([x], a.jres)[0] if a.res != a.jres else cur
            if len(a.jres) > 1: raise SystemExit("--jres takes one value")
            Jm = np.zeros((len(ref["mercier"]), k)); Ja = np.zeros((len(a.res), k)); ia = a.res.index(a.jres[0]) if a.jres[0] in a.res else None
            for i, o in enumerate(ex.map(_eval, [(dj(x + a.h * S[j] * np.eye(k)[j]), a.fid, a.wgamma > 0, dj(x), a.jres) for j in range(k)])):
                if o is None: bad += 1; continue
                Jr[i] = (o["r"] - ref["r"]) / a.h; JB[:, i] = (o["B"] - ref["B"]) / a.h
                Jc[:, i] = (o["c"] - ref["c"]) / a.h; Jm[:, i] = (tm(o["mercier"]) - tm(ref["mercier"])) / a.h
                if ia is not None: Ja[ia, i] = (amp(o["mercier"])[0] - amp(parts(cur["mercier"])[ia])[0]) / a.h
            # rows of the Mercier Jacobian spoiled by a spike of the cheap resolution: interpolate
            D = ref["mercier"]; s_ = np.linspace(0, 1, len(D)); P = np.pad(D, 3, mode="edge")
            med = np.median([P[i:i + len(D)] for i in range(7)], axis=0)
            nr = len(a.res); good = np.abs(D - med) <= 0.01 + 0.3 * np.abs(med)
            Jm = np.stack([np.interp(np.linspace(0, 1, len(cur["mercier"]) // nr), s_[good], Jm[good, i]) for i in range(k)], axis=1)
            Jm = np.tile(Jm, (nr, 1)); Jr = np.tile(Jr, (1, nr)) / np.float32(np.sqrt(nr))
            return Jr, JB, Jc, Jm, Ja, bad
        while (time.time() - t0) / 60 < a.minutes:
            if it and it % (a.reuse + 1):
                u = last[0]; q = u / (u @ u); o, p_ = cur, last[1]
                Jr += np.outer(q, (o["r"] - p_["r"]) - u @ Jr).astype(np.float32); JB += np.outer(o["B"] - p_["B"] - JB @ u, q)
                Jc += np.outer(o["c"] - p_["c"] - Jc @ u, q); Jm += np.outer(tm(o["mercier"]) - tm(p_["mercier"]) - Jm @ u, q)
                Ja += np.outer(amp(o["mercier"]) - amp(p_["mercier"]) - Ja @ u, q)
            elif it == 0 and a.jac and os.path.exists(a.jac):
                q = np.load(a.jac); Jr, JB, Jc, Jm, Ja = q["Jr"], q["JB"], q["Jc"], q["Jm"], q["Ja"]; bad = 0
            else:
                Jr, JB, Jc, Jm, Ja, bad = jacobian()
                if a.jac: np.savez(a.jac, Jr=Jr, JB=JB, Jc=Jc, Jm=Jm, Ja=Ja)
            G = (Jr @ Jr.T).astype(float) * 1e4 * a.wqi; g = (Jr @ cur["r"]).astype(float) * 1e4 * a.wqi
            G += np.diag(ws * S ** 2); g += ws * S * x
            lg = np.log(max(cur["c"][4], 1e-9)); m0 = tm(cur["mercier"]); a0 = amp(cur["mercier"]); wm = a.wmerc / (1 + np.maximum(0, -m0) ** 2 / MC ** 2) ** 2

            def model(v, mu):
                u, lo = v[:k], v[k]; hh, hl = hinge(cur["B"] + JB @ u, lo); c = cur["c"] + Jc @ u
                dl = Jc[4] / max(cur["c"][4], 1e-9); c[4] = np.exp(min(lg + dl @ u, 5)); vc = viol(c)
                D = np.vstack([Jc[0] / a.aspect, -Jc[1] / a.iota, Jc[2] / a.elong, -Jc[3] / max(a.beta, 1e-9), dl, -Jc[7] / max(a.lmin, 1e-9), -Jc[8] / max(a.ilo, 1e-9), Jc[9] / a.ihi])
                hm = np.maximum(0, -(m0 + Jm @ u)); va = a0 + Ja @ u; ha = np.sign(va) * np.maximum(0, abs(va) - .02)
                f = g @ u + .5 * u @ G @ u + .5 * wB2 * ((hh ** 2).sum() + (hl ** 2).sum()) + .5 * ((wc * vc) ** 2).sum() + .5 * (wm * hm ** 2).sum() + .5 * a.wamp * ha @ ha + .5 * mu * u @ u
                gu = g + G @ u + wB2 * (JB.T @ (hh - hl)) + D.T @ (wc ** 2 * vc) - Jm.T @ (wm * hm) + a.wamp * Ja.T @ ha + mu * u
                return f, np.r_[gu, wB2 * (-rr * hh.sum() + hl.sum())]
            ok = False
            for _ in range(3):
                mus = [mu * .1, mu * .4, mu * 1.5, mu * 6]
                us = [minimize(model, np.r_[np.zeros(k), .8], args=(z,), jac=True, method="L-BFGS-B", options={"maxiter": 3000, "maxfun": 4000}).x[:k] for z in mus]
                rs = run([x + S * u for u in us]); cs = [cost(o, x + S * u) for o, u in zip(rs, us)]
                for u, o in zip(us, rs):
                    if o is not None and feasible(o):
                        print(f"  FEASIBLE (own estimate) beta={o['c'][3]:.5f} lqi={np.log10(o['c'][10]):.4f}", flush=True)
                        if o["c"][3] > best: best = o["c"][3]; open(a.out + ".feasible", "w").write(dj(x + S * u))
                if a.debug:
                    json.dump([dict(mu=z, design=json.loads(dj(x + S * u)), mercier=None if o is None else o["mercier"].tolist()) for z, u, o in zip(mus, us, rs)], open(a.out + ".trials", "w"))
                    print("  now", terms((cur["r"].astype(float) ** 2).sum(), cur["B"], cur["c"], m0))
                    for z, u, o in zip(mus, us, rs):
                        r2 = (cur["r"].astype(float) ** 2).sum() + (2 * (Jr @ cur["r"]).astype(float) @ u + u @ (Jr @ Jr.T).astype(float) @ u)
                        c = cur["c"] + Jc @ u; c[4] = np.exp(lg + Jc[4] / cur["c"][4] @ u)
                        print(f"  mu={z:.1e} |u|={np.linalg.norm(u):.3f} pred", terms(r2, cur["B"] + JB @ u, c, m0 + Jm @ u),
                              "act", o and terms((o["r"].astype(float) ** 2).sum(), o["B"], o["c"], tm(o["mercier"])), "amp", np.round(a0 + Ja @ u, 3), o and np.round(amp(o["mercier"]), 3), flush=True); j = int(np.argmin(cs))
                if cs[j] < cost(cur) * (1 - 1e-4):
                    ok = True; last = (us[j], cur); x = x + S * us[j]; cur = rs[j]; mu = max(mus[j], 1e-4); break
                mu *= 200
            it += 1; show(f"{it:3d}" + (f" bad={bad}" if bad else ""))
            with open(a.out, "w") as f: f.write(dj(x))
            if not ok: print("stalled"); break
    print("done")


if __name__ == "__main__":
    main()
