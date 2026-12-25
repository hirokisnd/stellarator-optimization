"""Second, independent evaluation of the Mercier criterion for a VMEC++ solution.

VMEC++ (with lbsubs=True, as the benchmark uses it) gets the parallel current from a
covariant field component B_s found by collocation on the angular grid. That linear
system can become singular at values of iota that are not physical resonances.

Here the parallel current comes from charge conservation, div J = 0, on each surface:

    B.grad(k) = -mu0 p' (B x grad s).grad(1/B^2),   k = mu0 J.B / B^2.

In straight-field-line angles the operator is diagonal, (iota m - n), so the only poles are
true rational surfaces iota = n/m of the modes kept. No radial derivative of B is used
apart from the net toroidal current. Everything else follows the VMEC++ definitions.

python src/mercier_check.py wout.nc [max_mode]
"""
import json, sys
import numpy as np

MU0 = 4e-7 * np.pi


def load(path):
    import netCDF4
    with netCDF4.Dataset(path) as d:
        return {k: np.asarray(v[:]) for k, v in d.variables.items() if v.dtype.kind in "fi"}


def evaluate(w, max_mode=32, nu=128, nv=96, surfaces=None, drives=()):
    """Return dict of arrays on the interior full-grid surfaces j = 1 .. ns-2.

    drives: (m, n) pairs; "drive_m_n" is the size of that harmonic of the source term relative
    to the largest one. It is what a rational surface iota = n/m divides by zero.
    """
    ns, nfp, sg = int(w["ns"]), int(w["nfp"]), int(w["signgs"]); ds = 1 / (ns - 1); s = np.arange(ns) * ds
    u = 2 * np.pi * np.arange(nu) / nu; v = 2 * np.pi * np.arange(nv) / nv / nfp
    def basis(xm, xn):
        a = u[:, None, None] * xm - v[None, :, None] * xn
        return np.cos(a), np.sin(a)
    C, S = basis(w["xm"], w["xn"]); Cn, Sn = basis(w["xm_nyq"], w["xn_nyq"])
    xm, xn, xmn, xnn = w["xm"], w["xn"], w["xm_nyq"], w["xn_nyq"]
    odd = xm % 2 == 1
    sh = (np.arange(ns) - .5) * ds; presh = w["pres"]; keys = "tbb tjb tjj DCurr DGeod iota".split()
    out = {k: [] for k in keys + [f"drive_{a}_{b}" for a, b in drives]}
    lam_h = w["lmns"]
    for j in surfaces if surfaces is not None else range(1, ns - 1):
        av = lambda a: .5 * (a[j] + a[j + 1])  # half grid -> full grid, as VMEC++ does
        iota = av(w["iotas"]); B2 = .5 * ((Cn @ w["bmnc"][j]) ** 2 + (Cn @ w["bmnc"][j + 1]) ** 2)
        g = Cn @ av(w["gmnc"]); Bu, Bv = Cn @ av(w["bsubumnc"]), Cn @ av(w["bsubvmnc"])
        # odd-m lambda behaves like sqrt(s): interpolate it accordingly
        q = np.where(odd, np.sqrt(s[j]) * .5 * (lam_h[j] / np.sqrt(sh[j]) + lam_h[j + 1] / np.sqrt(sh[j + 1])), av(lam_h))
        lam, lam_u = S @ q, C @ (q * xm)
        psi = float((g * (Cn @ av(w["bsupvmnc"]))).mean())      # sqrt(g) B^v = psi (1 + lam_u)
        pp = MU0 * (presh[j + 1] - presh[j]) / ds
        Ip = (w["buco"][j + 1] - w["buco"][j]) / ds
        h = 1 / B2; H = np.fft.fft2(h)
        hu = np.fft.ifft2(1j * np.fft.fftfreq(nu, 1 / nu)[:, None] * H).real
        hv = np.fft.ifft2(1j * nfp * np.fft.fftfreq(nv, 1 / nv)[None, :] * H).real
        jac = 1 + lam_u
        Q = -pp * (Bv * hu - Bu * hv) / (psi * jac)             # (d_v + iota d_theta) k = Q
        th = u[:, None] + lam; m = np.arange(max_mode + 1); E = np.exp(-1j * m[:, None, None] * th)
        F = np.fft.fft((E * (Q * jac)).mean(1), axis=1) / nv     # coefficient of exp(i(m theta + k nfp v)), k = fft index
        k = np.fft.fftfreq(nv, 1 / nv); den = iota * m[:, None] + k[None, :] * nfp
        F[:, np.abs(k) > max_mode] = 0; F[0, 0] = 0; den[0, 0] = 1
        K = F / (1j * den); K[0] *= .5                           # m = 0 is counted twice by 2 Re below
        kk = 2 * (np.conj(E) * (np.fft.ifft(K, axis=1) * nv)[:, None, :]).sum(0).real
        kk += (Ip + pp * (Bu * h).mean()) / psi - (kk * jac).mean()
        for a, b in drives:
            out[f"drive_{a}_{b}"].append(float(abs(F[a, (-b // nfp) % nv]) / np.abs(F).max()))
        R, Z = C @ w["rmnc"][j], S @ w["zmns"][j]
        Ru, Rv = -S @ (w["rmnc"][j] * xm), S @ (w["rmnc"][j] * xn); Zu, Zv = C @ (w["zmns"][j] * xm), -C @ (w["zmns"][j] * xn)
        phr = 2 * np.pi * .5 * (w["phips"][j] + w["phips"][j + 1]) * sg if "phips" in w else 2 * np.pi * psi
        phr = 2 * np.pi * psi * sg if abs(abs(phr) - abs(2 * np.pi * psi)) > 1e-3 * abs(phr) else phr
        gr = g / phr; gpp = gr ** 2 / ((Ru ** 2 + Zu ** 2) * R ** 2 + (Ru * Zv - Rv * Zu) ** 2); W = 4 * np.pi ** 2 * B2 * gr * gpp
        tbb, tjb, tjj = W.mean(), (kk * W).mean(), (kk ** 2 * W).mean()
        shear = (w["iotas"][j + 1] - w["iotas"][j]) / ds / phr; ip = sg * 2 * np.pi * Ip / phr
        for key, val in zip(keys, (tbb, tjb, tjj, -shear * (tjb - ip * tbb), tjb ** 2 - tbb * tjj, iota)): out[key].append(val)
    out = {k: np.array(a) for k, a in out.items()}; js = np.array(list(surfaces if surfaces is not None else range(1, ns - 1)))
    out["j"] = js; out["DMerc"] = w["DShear"][js] + w["DWell"][js] + out["DCurr"] + out["DGeod"]
    return out


if __name__ == "__main__":
    w = load(sys.argv[1]); o = evaluate(w, int(sys.argv[2]) if len(sys.argv) > 2 else 32)
    print(json.dumps({k: v.tolist() for k, v in o.items()}))
