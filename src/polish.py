"""Last step: the smallest shape change that makes a nearly feasible max_beta design feasible.

Everything is evaluated with the scorer's resolution. The scorer's own numbers (not the
smooth surrogates of gn.py) are linearised once by finite differences, the least-norm
correction meeting all limits with a margin is solved for, and Broyden updates refine it.

python src/polish.py design.json out.json [--h 0.005] [--rounds 12] [--margin 1.0]
"""
import argparse, json, multiprocessing as mp, os, sys, time, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.optimize import minimize
import evaluator


def _eval(a):
    return evaluator.evaluate(a[0], base=a[1], res=10)


def softmin(D, T=1e-3):
    return D.min() - T * np.log(np.exp(-(D - D.min()) / T).sum())


def feasible(o):
    c, B = o["c"], o["B"]
    return bool(c[0] < 12 and c[1] >= .225 and c[2] <= 7 and c[4] < .01 and c[10] <= 1e-4
                and (B.max() - B.min()) / (B.max() + B.min()) <= .2 and softmin(o["mercier"]) > 0)


def vec(o):  # log10 qi, elongation, aspect, iota, log gamma_c, beta, |B|, asinh(Mercier)
    c = o["c"]
    return np.r_[np.log10(c[10]), c[2], c[0], c[1], np.log(c[4]), c[3], o["B"], np.arcsinh(o["mercier"] / .02)]


def main():
    p = argparse.ArgumentParser(); A = p.add_argument
    A("init"); A("out"); A("--h", type=float, default=.005); A("--rounds", type=int, default=12)
    A("--margin", type=float, default=1.0); A("--workers", type=int, default=4); A("--beta", type=float, default=0.0)
    A("--dmin", type=float, default=.0035); A("--jac", default="")
    a = p.parse_args(); t0 = time.time()
    d = json.load(open(a.init)); R = np.array(d["boundary"]["r_cos"]); Z = np.array(d["boundary"]["z_sin"])
    n = R.shape[1] // 2; mask = np.ones(R.shape, bool); mask[0, :n + 1] = False; nb = mask.sum()
    M, N = np.meshgrid(np.arange(len(R)), np.arange(-n, n + 1), indexing="ij")
    sc = .05 * np.exp(-.6 * (np.maximum(M, abs(N)) - 1))[mask]; S = np.r_[sc, sc, .3]; k = len(S)

    def dj(u):
        q = json.loads(json.dumps(d)); r, z = R.copy(), Z.copy(); s = u * S
        r[mask] += s[:nb]; z[mask] += s[nb:-1]
        q["boundary"].update(r_cos=r.tolist(), z_sin=z.tolist()); q["pressure"]["axis_pressure"] *= float(np.exp(s[-1]))
        return json.dumps(q)

    base = dj(np.zeros(k)); best = 0.0
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("forkserver")) as ex:
        run = lambda us: list(ex.map(_eval, [(dj(u), base) for u in us]))
        def show(tag, o, u):
            D = o["mercier"]; B = o["B"]; c = o["c"]
            print(f"{tag} t={time.time()-t0:5.0f} |u|={np.linalg.norm(u):.4f} lqi={np.log10(c[10]):.4f} el={c[2]:.4f} mir={(B.max()-B.min())/(B.max()+B.min()):.4f} "
                  f"beta={c[3]:.5f} gam={c[4]:.4f} iota={c[1]:.4f} merc={D.min():.4f} soft={softmin(D):.4f} {'FEASIBLE' if feasible(o) else ''}", flush=True)
        o0 = run([np.zeros(k)])[0]; show("start", o0, np.zeros(k)); y0 = vec(o0); nB = len(o0["B"]); beta = a.beta or o0["c"][3]
        if a.jac and os.path.exists(a.jac): J = np.load(a.jac)
        else:
            J = np.zeros((len(y0), k)); bad = 0
            for i, o in enumerate(ex.map(_eval, [(dj(a.h * np.eye(k)[j]), base) for j in range(k)])):
                if o is None: bad += 1
                else: J[:, i] = (vec(o) - y0) / a.h
            print(f"jacobian t={time.time()-t0:.0f} bad={bad}", flush=True); np.save(a.jac or a.out + ".jac.npy", J)
        ref_u, ref_y = np.zeros(k), y0
        def solve(margin, dmin, stiff):
            """least |u| with the linear model around the reference point"""
            c0 = ref_y - J @ ref_u; e = 1e4 * stiff
            def f(v):
                u, lo = v[:k], v[k]; y = c0 + J @ u; g = np.zeros(len(y)); F = .5 * u @ u
                def up(i, lim, w):
                    nonlocal F
                    t = max(0., y[i] - lim); F += .5 * e * w * t * t; g[i] += e * w * t
                up(0, -4 - .006 * margin, 300.); up(1, 7 - .015 * margin, 30.); up(2, 11.95, 1.)
                t = y[5] / beta - 1; F += .5 * e * 100 * t * t; g[5] += e * 100 * t / beta
                q = (1.2 - .004 * margin) / (.8 + .004 * margin); B = y[6:6 + nB]
                hh = np.maximum(0, B - q * lo); hl = np.maximum(0, lo - B); w = e * 100
                F += .5 * w * (hh @ hh + hl @ hl); g[6:6 + nB] += w * (hh - hl)
                hm = np.maximum(0, np.arcsinh(dmin / .02) - y[6 + nB:]); F += .5 * e * hm @ hm; g[6 + nB:] -= e * hm
                return F, np.r_[u + J.T @ g, w * (-q * hh.sum() + hl.sum())]
            return minimize(f, np.r_[ref_u, o0["B"].min()], jac=True, method="L-BFGS-B", options=dict(maxiter=6000, maxfun=9000)).x[:k]
        def merit(o):
            if o is None: return 9e9
            c, B = o["c"], o["B"]; h = lambda x: max(0., x)
            return (h(np.log10(c[10]) + 4.0005) * 30 + h(c[2] - 6.9995) * 3 + h((B.max() - B.min()) / (B.max() + B.min()) - .1999) * 300
                    + h(.0002 - softmin(o["mercier"])) * 100)
        cur = merit(o0)
        for r in range(a.rounds):
            us = [solve(a.margin * f, a.dmin * g, 1.) for f, g in ((.4, .8), (.8, 1.), (1.5, 1.2))]
            us.append(ref_u + .5 * (us[1] - ref_u))
            rs = run(us); ms = [merit(o) for o in rs]
            for u, o in zip(us, rs):
                if o is None: print("  no convergence"); continue
                show(f" {r:2d} m={merit(o):.4f}", o, u)
                if feasible(o) and o["c"][3] > best:
                    best = o["c"][3]; open(a.out, "w").write(dj(u))
            if best: break
            for i in np.argsort(ms)[::-1]:  # Broyden, best trial last
                if rs[i] is None: continue
                s = us[i] - ref_u; y = vec(rs[i])
                if s @ s > 1e-14: J += np.outer(y - ref_y - J @ s, s) / (s @ s)
            i = int(np.argmin(ms))
            if ms[i] < cur: cur = ms[i]; ref_u, ref_y = us[i], vec(rs[i]); open(a.out + ".last", "w").write(dj(ref_u))
    print("done, feasible" if best else "done, not feasible")


if __name__ == "__main__":
    main()
