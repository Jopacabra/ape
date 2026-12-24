r"""
Where gluons appear: the numbers of claude_docs/emission_position.md. Standalone, ~20 s. Not pass/fail, except for the algebra.

    python tests/validate_emission_position.py

1.  The second order in opacity (reaction operator of Gyulassy, Levai, Vitev), averaged over the phase of the first scattering, is
    (1 - cos) * [N_1 gluon scattered again] + cos * [one emission with the total kick], with the phase counted from the first centre.
2.  c_1: the step that forms as many gluons as the weight 1 - cos(z / tau_f), for a power law and for N_0 with the running coupling.
3.  Scattering centres of N_1 within the windows of a brick (T1 at u = 0, fixed coupling), and the path that is left to the gluons in the
    medium for several positions.
"""
import os
import sys

import numpy as np
from scipy.special import gamma

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import coupling  # noqa: E402

HBARC = 0.1973269804


def second_order():
    rng, worst = np.random.default_rng(1), 0.0
    c = lambda v: v / (v @ v)
    n1 = lambda a, b: 2.0 * (a @ a - a @ b)  # N_1 where a is the amplitude before the kick, b the one without it
    for _ in range(2000):
        k, q1, q2 = rng.normal(size=(3, 2))
        phase = rng.uniform(0.0, 9.0)
        H, C2, C12 = c(k), c(k - q2), c(k - q1 - q2)
        full = -2.0 * C12 @ ((C2 - C12) + (H - C2) * np.cos(phase))
        parts = n1(C12, C2) * (1.0 - np.cos(phase)) + n1(C12, H) * np.cos(phase)
        worst = max(worst, abs(full - parts) / (abs(full) + abs(parts) + 1e-12))
    print(f"1. Second order in opacity: largest relative deviation of the decomposition {worst:.1e}")
    assert worst < 1e-8


def c1_power(nu):
    """[Gamma(1 + nu) cos(pi nu / 2)]^(1 / nu) for dN / dln k_perp^2 ~ k_perp^(2 nu), -2 < nu < 1."""
    nu = nu + 1e-6 if abs(nu) < 1e-6 or abs(nu + 1.0) < 1e-6 else nu
    return float((gamma(1.0 + nu) * np.cos(0.5 * np.pi * nu)) ** (1.0 / nu))


def c1_running(k_min, omega, k):
    """The same for N_0 ~ alpha_s(k_perp^2) between k_min and omega, at the time when the step is at k."""
    log = np.linspace(2.0 * np.log(k_min), 2.0 * np.log(omega), 40001)
    k2, d = np.exp(log), log[1] - log[0]
    p = np.asarray(coupling.alpha_s(k2), dtype=float)
    above = np.trapezoid(np.where(k2 > k * k, p, 0.0), dx=d)
    c = np.linspace(0.05, 2.0, 400)
    f = np.array([np.trapezoid(p * (1.0 - np.cos(a * k2 / k ** 2)), dx=d) for a in c]) - above
    i = np.flatnonzero(np.diff(np.sign(f)) > 0)
    return float(c[i[0]] - f[i[0]] * (c[i[0] + 1] - c[i[0]]) / (f[i[0] + 1] - f[i[0]])) if i.size else np.nan


def steps():
    print("2. c_1 of the step that forms as many gluons as 1 - cos(z / tau_f)")
    print("   power law nu:       " + "  ".join(f"{nu:g}: {c1_power(nu):.3f}" for nu in (-1.0, -0.75, -0.5, -0.4, -0.2, -0.1, 0.0, 0.25, 0.5)))
    for k_min in (0.65, 1.5):
        for omega in (3.0, 10.0, 40.0):
            ks = [k for k in (2.0 * k_min, 3.0 * k_min, omega / 4.0, omega / 2.0) if 2.0 * k_min <= k <= omega / 2.0]
            print(f"   N_0, k_perp from {k_min:g} GeV to omega = {omega:g} GeV:  " + "  ".join(f"k_perp {k:g}: {c1_running(k_min, omega, k):.2f}" for k in ks))


def centres(E=100.0, T=0.3, L=4.0, g=2.0, c1=0.6):
    mu = g * T * np.sqrt(1.5)
    x, w = np.polynomial.legendre.leggauss(160)
    angle, w_angle = 0.5 * np.pi * (x + 1.0), np.pi * w
    log_l = np.linspace(np.log(0.02), np.log(60.0), 900)
    l = np.exp(log_l)[:, None]
    z = (np.arange(1200) + 0.5) * L / 1200
    rows = {}

    def add(name, weight, **values):
        row = rows.setdefault(name, {"weight": 0.0})
        row["weight"] += weight
        for key, value in values.items():
            row[key] = row.get(key, 0.0) + weight * value

    for k in np.geomspace(mu, 25.0, 36):
        q2 = k * k + l ** 2 - 2.0 * k * l * np.cos(angle)
        rate = np.where(q2 < E * mu, 1.0 / (q2 + mu * mu) ** 2, 0.0)
        CC, CH, HH = 1.0 / l ** 2, np.cos(angle) / (k * l), 1.0 / k ** 2
        measure = l[:, 0] ** 2 * (log_l[1] - log_l[0])
        new, full = (rate * (CC + HH - 2.0 * CH)) @ w_angle * measure, (rate * 2.0 * (CC - CH)) @ w_angle * measure
        for omega in np.geomspace(1.5 * mu, 0.5 * E, 30):
            if k > omega:
                continue
            tau_f = 2.0 * omega * HBARC / k ** 2
            formed = 1.0 - np.cos(np.outer(z / (2.0 * omega * HBARC), l[:, 0] ** 2))
            n_new, n_full = formed @ new, formed @ full
            window = (z / tau_f // (2.0 * np.pi)).astype(int)
            for n in range(window.max() + 1):
                here = window == n
                opened = 2.0 * np.pi * n * tau_f
                psi, total = z[here] / tau_f - 2.0 * np.pi * n, k * k * n_full[here].sum()
                if total <= 0.0:
                    continue
                a, b = n_full[here] / n_full[here].sum(), n_new[here] / n_new[here].sum()
                middle = psi.mean()  # constant density: the centre of the part of the window inside the brick
                left = lambda phase, weights=1.0: float(np.sum(np.clip(L - opened - np.asarray(phase) * tau_f, 0.0, None) * weights))
                complete = opened + 2.0 * np.pi * tau_f <= L
                for name in ("all", f"window {n + 1}" if complete and n < 2 else "later windows" if complete else "cut off by the exit"):
                    add(name, total, centre=middle, signed=(psi * a).sum(), before=left(1.0), now=left(middle + c1), glv=left(psi + c1, a))
                    add(name + " new", k * k * n_new[here].sum(), mean=(psi * b).sum(), early=b[psi < 1.0].sum())
    print(f"3. Scattering centres of N_1, phase since the window opened. Gluon, {E:g} GeV, T = {T:g} GeV, {L:g} fm, fixed coupling g = {g:g}, no flow")
    print(f"   {'':<20} share of N_1 | centre of the window | mean of N_1 (signed) | mean, new radiation | new radiation before phase 1 |"
          f" path left [fm]: at phase 1, centre + {c1:g}, every gluon at its scattering + {c1:g}")
    for name in ("window 1", "window 2", "later windows", "cut off by the exit", "all"):
        r, s = rows[name], rows[name + " new"]
        v, u = {key: x / r["weight"] for key, x in r.items()}, {key: x / s["weight"] for key, x in s.items()}
        print(f"   {name:<20} {r['weight'] / rows['all']['weight']:12.2f} | {v['centre']:20.2f} | {v['signed']:20.2f} | {u['mean']:19.2f} | {u['early']:28.2f} |"
              f" {v['before']:.2f}  {v['now']:.2f}  {v['glv']:.2f}")


if __name__ == "__main__":
    second_order()
    steps()
    centres()
