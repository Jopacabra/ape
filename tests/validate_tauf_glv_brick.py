r"""
Validate RAD_MODEL "tauf_aniso_nn" against explicit evaluation of the first-order-in-opacity spectrum.

Setup: a single parton born at z = 0 inside a static, uniform brick (temperature T, length L) with no flow.
No collisional transfer, no drift (zero at u = 0), and only the first radiation generation (only the parent is
evolved). This is the regime where the shell algorithm has an exact analytic target.

What must agree, and where
--------------------------
Let N_c(z_a, z_b) be the explicit expected number of gluons in shell cell c from scattering centres in [z_a, z_b]:

    N_c = (8 pi mu^2 / lambda_g) C_R g^2 / (2 (2 pi)^3 (2 pi)^2)  *  int_cell  [T1 + T234](x, k; E, mu, u = 0, z_a, z_b) / x  dx d^2k

This uses the same kernel the emulator is trained on (flow-rad-nn/integration.py, analytic z-integral). T1 is
evaluated here by deterministic quadrature and T234 by integration.compute_t234_harmonics_grid.

1a. Plumbing (deterministic). Accumulating step by step without releasing must reproduce the explicit kernel
    evaluated with the accumulator's own cell rule. With --emulator exact this checks normalization, units,
    x = omega / E, masking and the step sum (expect ~1e-12). With --emulator nn it measures the emulator's
    error integrated along the path.

1b. Shell-grid discretization (deterministic). The same accumulator compared against the true cell integral of
    the explicit spectrum. The kinematic edges are integrated exactly in k_perp^2, on a fixed fine resolution
    that does not depend on the shell grid.

2.  Algorithm expectation (deterministic). Releases happen at step ends whenever the path crosses a multiple of
    RELEASE_PHASE * tau_f(c), plus a flush at exit. The algorithm emits, on average,
        E_c = sum over windows w of max(0, N_c(w)) .
    This equals the N=1 result N_c(0, L) exactly in every cell where no window is negative. The script reports
    where that fails, binned in L / tau_f. That is the analytic answer to "in what regime does it recover N=1".

3.  Monte Carlo. Run evolve_particle many times and histogram the emitted gluons on the same (k_perp, omega)
    grid, in the birth frame. Without recoil (the default) the emitter is unchanged, the Poisson process is
    exact, and the histogram must match the simulation's own released probability times the in-cell kinematic
    acceptance within statistics (Pearson chi^2). With --recoil, the residual measures the recoil effect on
    x = omega / E and on the kinematic bounds.

Also reported: the share of T234 in the u = 0 spectrum. At u = 0 the kernel is NOT the textbook GLV result
(T1 alone); T3 + T4 survive, as terms proportional to sin(omega_k z).

Usage, from the project root (needs user_config.yml, flow-rad-nn on the path, and the `vegas` package):
    python tests/validate_tauf_glv_brick.py --emulator exact
    python tests/validate_tauf_glv_brick.py --emulator nn --events 2000
    python tests/validate_tauf_glv_brick.py --emulator exact --recoil --events 300
    python tests/validate_tauf_glv_brick.py --selfcheck          # T1 quadrature vs VEGAS at a few points
Add --plot validation.png for marginals and a ratio map. --nk / --nw / --nksub / --nwsub override the shell grid.
"""
import argparse
import os
import sys
import time
import types

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "flow-rad-nn"))

HBARC = 0.1973269804  # GeV fm, as in ape


###########
# Imports #
###########
def _import_stack(need_nn):
    """Import ape modules. Without torch (exact mode only), install minimal stand-ins for torch/radiation_nn."""
    try:
        import torch  # noqa: F401
        have_torch = True
    except Exception:
        have_torch = False
        if need_nn:
            sys.exit("--emulator nn needs torch.")
        _torch = types.ModuleType("torch")
        _torch_c = types.ModuleType("torch._C")
        _torch_c.NoneType = type(None)
        _torch.Tensor = type("Tensor", (), {})
        _torch._C = _torch_c
        sys.modules["torch"], sys.modules["torch._C"] = _torch, _torch_c

    if not have_torch:
        # radiation_nn needs torch; reproduce its numpy kinematic_domain exactly (flow-rad-nn radiation_nn.py)
        mod = types.ModuleType("radiation_nn")

        def kinematic_domain(x, E, mu, u_perp):
            x, E, mu, u_perp = (np.asarray(a, dtype=float) for a in (x, E, mu, u_perp))
            E = E / np.sqrt(1.0 - u_perp ** 2)
            x_min = 2.0 ** 0.5 * mu / E
            x_max = 1.0 - x_min
            kperp_min_sq = mu ** 2
            kperp_max_sq = np.maximum(kperp_min_sq, np.minimum(x ** 2, (1 - x) ** 2) * E ** 2 - mu ** 2)
            kperp_min = mu * np.ones_like(kperp_max_sq)
            valid = (E > mu) & (x > x_min) & (x < x_max) & (kperp_max_sq > kperp_min_sq)
            return x_min, x_max, kperp_min, kperp_max_sq, valid

        mod.kinematic_domain = kinematic_domain
        mod.RadiationEmulatorInference = None
        sys.modules["radiation_nn"] = mod

    import integration  # flow-rad-nn: explicit kernel (needs `vegas`)
    import config
    import hard_particles
    import plasma
    import plasma_interaction as pi
    import parton_evolution
    from radiation_nn import kinematic_domain
    return types.SimpleNamespace(integration=integration, config=config, hard_particles=hard_particles,
                                 plasma=plasma, pi=pi, parton_evolution=parton_evolution,
                                 kinematic_domain=kinematic_domain)


###################
# Explicit kernel #
###################
def _z_integral(omega, z0, zf):
    """int_{z0}^{zf} (1 - cos(omega z)) dz, numerically stable for small omega."""
    omega = np.asarray(omega, dtype=float)
    dz = zf - z0
    small = omega * max(abs(z0), abs(zf)) < 1e-3
    w = np.where(small, 1.0, omega)
    full = dz - 2.0 * np.cos(w * (z0 + zf) / 2.0) * np.sin(w * dz / 2.0) / w
    series = omega ** 2 * (zf ** 3 - z0 ** 3) / 6.0 - omega ** 4 * (zf ** 5 - z0 ** 5) / 120.0
    return np.where(small, series, full)


class ExplicitKernel:
    """
    Raw u = 0 kernel in the emulator's convention: (T1 + T234) / (x (2 pi)^2), with z integrated over [z0, zf] in GeV^-1.

    T1(u=0) = int_0^{q_max} dq int_0^{2pi} dphi  q / (q^2 + mu^2)^2  *  4 k.q / (k^2 |k - q|^2)  *  int dz (1 - cos(omega_{k-q} z)),
    omega_{k-q} = |k - q|^2 / (2 x E), q_max = sqrt(3 E mu), matching integration._T1OnlyIntegrand.
    Quadrature: Gauss-Legendre in q, split at q = k (log-mapped above k), and Gauss-Legendre in phi on [0, pi]
    (the integrand is even in phi).
    """

    def __init__(self, stack, nq=64, nphi=96):
        self.s = stack
        self.nq, self.nphi = nq, nphi
        self._gq = np.polynomial.legendre.leggauss(nq)
        self._gp = np.polynomial.legendre.leggauss(nphi)
        self._cache = {}

    def t1(self, x_values, k_values, E, mu, z0, zf):
        """T1 at u = 0, shape (n_k, n_x)."""
        x = np.asarray(x_values, dtype=float)[:, None, None]
        q_max = np.sqrt(3.0 * E * mu)
        tp, wp = self._gp
        phi = 0.5 * np.pi * (tp + 1.0)
        wphi = 0.5 * np.pi * wp * 2.0  # [0, pi] nodes, doubled by symmetry
        tq, wq = self._gq
        out = np.zeros((len(k_values), x.shape[0]))
        for i, k in enumerate(np.asarray(k_values, dtype=float)):
            qs, ws = [], []
            a = min(k, q_max)
            qs.append(0.5 * a * (tq + 1.0)); ws.append(0.5 * a * wq)
            if k < q_max:  # log-map [k, q_max]: q = k exp(s)
                smax = np.log(q_max / k)
                s = 0.5 * smax * (tq + 1.0)
                q2 = k * np.exp(s)
                qs.append(q2); ws.append(0.5 * smax * wq * q2)
            q = np.concatenate(qs)[None, :, None]
            w = np.concatenate(ws)[None, :, None]
            cphi = np.cos(phi)[None, None, :]
            kmq2 = np.maximum(k * k + q * q - 2.0 * k * q * cphi, 1e-300)
            kq = k * q * cphi
            omega = kmq2 / (2.0 * x * E)
            integrand = q / (q * q + mu * mu) ** 2 * 4.0 * kq / (k * k * kmq2) * _z_integral(omega, z0, zf)
            out[i] = np.einsum("xqp,xqp->x", integrand * w, np.broadcast_to(wphi[None, None, :], integrand.shape))
        return out

    def t234(self, x_values, k_values, E, mu, z0, zf):
        """A0 of T2 + T3 + T4 at u = 0 (A1 = A2 = 0 there), shape (n_k, n_x)."""
        A0, _, _ = self.s.integration.compute_t234_harmonics_grid(
            np.asarray(x_values, float), np.asarray(k_values, float), E, mu, 0.0, z0, zf)
        return A0.T

    def raw(self, x_values, k_values, E, mu, z0, zf, terms="all", mask=True):
        """(T1 [+ T234]) / (x (2 pi)^2), shape (n_k, n_x), optionally masked like the emulator."""
        key = (terms, mask, round(E, 9), round(mu, 12), round(z0, 9), round(zf, 9),
               np.asarray(x_values, float).tobytes(), np.asarray(k_values, float).tobytes())
        if key in self._cache:
            return self._cache[key]
        x = np.asarray(x_values, float)
        k = np.asarray(k_values, float)
        val = self.t1(x, k, E, mu, z0, zf)
        if terms == "all":
            val = val + self.t234(x, k, E, mu, z0, zf)
        val = val / (x[None, :] * (2.0 * np.pi) ** 2)
        if mask:
            _, _, kmin, kmax2, valid = self.s.kinematic_domain(x[None, :], E, mu, u_perp=0.0)
            ok = valid & (k[:, None] > kmin) & (k[:, None] ** 2 < kmax2)
            val = np.where(ok, val, 0.0)
        self._cache[key] = val
        return val


class ExactEmulator:
    """Drop-in for RadiationEmulatorInference.compute_dNdxd2k_grid, using the explicit u = 0 kernel."""

    def __init__(self, kernel):
        self.kernel = kernel

    def compute_dNdxd2k_grid(self, E, z0, u_perp, mu, x_values, k_perp_values, phi_values,
                             mask=True, t234=True, delta_z=0.1 / HBARC):
        if u_perp > 1e-12:
            raise ValueError("ExactEmulator implements u = 0 only.")
        raw = self.kernel.raw(x_values, k_perp_values, E, mu, z0, z0 + delta_z,
                              terms="all" if t234 else "t1", mask=mask)
        grid = np.broadcast_to(raw[:, None, :], (len(k_perp_values), len(phi_values), len(x_values))).copy()
        return grid, None, None, None


##########
# Medium #
##########
class Brick:
    """Static uniform slab 0 <= x < L (fm), no flow; medium starts at the parton's birth time."""

    def __init__(self, T, L, dt, tau0):
        self.T, self.L, self.dt = T, L, dt
        self.tau0, self.tauf = tau0, 1e3

    def _inside(self, point):
        return 0.0 <= point[1] < self.L - 0.5 * self.dt  # exactly round(L/dt) steps despite float drift

    def temp(self, point):
        return np.array([self.T if self._inside(point) else 0.0])

    def x_vel(self, point):
        return np.array([0.0])

    y_vel = z_vel = x_vel


############
# Analysis #
############
def explicit_cumulative(s, kernel, grid, E, T, CR, z_values, terms="all", n_sub=0):
    """
    N_c(0, z) per (k_perp, omega) shell for each z in z_values (fm), summed over phi, shape (n_z, n_k, n_w).
    Each z is a single explicit [0, z] interval -- not a sum of steps.

    n_sub = 0: the accumulator's own rule (ShellAccumulator.cell_rule). Algebra check only.
    n_sub > 0: the true cell integral. Midpoint rule in log omega with 2 n_sub points across the omega range;
               in k_perp^2, n_sub points across the k_perp range, laid out inside the exact allowed window
               mu^2 < k^2 < kmax^2(omega) intersected with each cell. The hard kinematic edges, where the
               spectrum is largest, are then integrated exactly in position and the result does not depend on
               the shell grid.
    """
    mu = s.pi.mu_DeBye(T=T)
    # Same prefactor as aniso_rad_dist, so it is checked independently in tests/test_tauf_radiation.py, not here
    norm = (CR * s.config.constants.G ** 2 * 8.0 * np.pi * mu ** 2 * s.pi.inv_lambda(T, hard_pid=21)
            / (2.0 * (2.0 * np.pi) ** 3))
    out = np.zeros((len(z_values), grid.n_kperp, grid.n_omega))

    if n_sub == 0:
        cols, x_eval, weight = grid.cell_rule(E, E, mu)  # u = 0: E_prime = E
        for i, z in enumerate(z_values):
            if z > 0.0 and cols.size:
                raw = kernel.raw(x_eval, grid.ks.ravel(), E, mu, 0.0, z / HBARC, terms=terms)
                raw = raw.reshape(grid.n_kperp, grid.n_ksub, x_eval.size)
                cell = (raw * weight).sum(axis=1).reshape(grid.n_kperp, cols.size, grid.n_wsub).sum(axis=2)
                out[i][:, cols] = norm * cell * 2.0 * np.pi
        return out

    nsk = max(1, int(np.ceil(n_sub / grid.n_kperp)))
    nsw = max(1, int(np.ceil(2 * n_sub / grid.n_omega)))
    fk = (np.arange(nsk) + 0.5) / nsk
    fw = (np.arange(nsw) + 0.5) / nsw
    lw = np.log(grid.w_edges)
    w_nodes = np.exp(lw[:-1, None] + np.diff(lw)[:, None] * fw[None, :])  # (n_w, nsw)
    w_wts = (np.diff(lw)[:, None] / nsw) * w_nodes / E  # d omega / E = omega d(log omega) / E
    k2e = grid.k_edges ** 2
    for i, z in enumerate(z_values):
        if z <= 0.0:
            continue
        for c in range(grid.n_omega):
            for j in range(nsw):
                w = w_nodes[c, j]
                x = w / E
                _, _, _, kmax2, ok = s.kinematic_domain(x, E, mu, u_perp=0.0)
                if not bool(ok):
                    continue
                lo = np.maximum(k2e[:-1], mu ** 2)
                hi = np.minimum(np.minimum(k2e[1:], float(kmax2)), w ** 2)
                width = np.clip(hi - lo, 0.0, None)  # (n_k,)
                if not width.any():
                    continue
                u = lo[:, None] + width[:, None] * fk[None, :]  # (n_k, nsk)
                kn = np.sqrt(np.where(width[:, None] > 0, u, 4.0 * mu ** 2))
                raw = kernel.raw(np.array([x]), kn.ravel(), E, mu, 0.0, z / HBARC, terms=terms, mask=False)
                raw = raw[:, 0].reshape(grid.n_kperp, nsk)
                cell = (raw * (width[:, None] / nsk)).sum(axis=1) * 0.5 * 2.0 * np.pi  # k dk dphi = du/2 dphi
                out[i][:, c] += norm * cell * w_wts[c, j]
    return out


def algorithm_expectation(grid, N_cum, z_steps, exit_release=True):
    """
    Replays the release schedule (step ends, RELEASE_PHASE * tau_f windows, exit flush) on a cumulative spectrum.
    Returns (released_pos, clipped_neg, exit_pos, exit_neg), each of shape (n_k, n_w).
    Isotropic at u = 0, so per-phi clipping equals clipping of the phi-sum.
    """
    n_k, n_w = grid.n_kperp, grid.n_omega
    rel_pos, clip_neg = np.zeros((n_k, n_w)), np.zeros((n_k, n_w))
    last = np.zeros((n_k, n_w))  # N_c at the last release
    nxt = grid.window.copy()
    for j, L in enumerate(z_steps):
        due = L >= nxt
        if due.any():
            dN = N_cum[j] - last
            rel_pos[due] += np.clip(dN[due], 0.0, None)
            clip_neg[due] += np.clip(-dN[due], 0.0, None)
            last[due] = N_cum[j][due]
            nxt[due] = (np.floor(L / grid.window[due]) + 1.0) * grid.window[due]
    dN = N_cum[-1] - last
    exit_pos = np.clip(dN, 0.0, None) if exit_release else np.zeros_like(dN)
    exit_neg = np.clip(-dN, 0.0, None)
    return rel_pos, clip_neg, exit_pos, exit_neg


def cell_acceptance(s, grid, E, mu, rng, n=4000):
    """
    Fraction of releases from each (k, omega) cell that _release accepts: omega is sampled log-uniformly in the
    cell, and accepted if the cell has a non-empty allowed k_perp window at that omega (and within the budget).
    """
    acc = np.zeros((grid.n_kperp, grid.n_omega))
    for c in range(grid.n_omega):
        w = np.exp(rng.uniform(np.log(grid.w_edges[c]), np.log(grid.w_edges[c + 1]), n))
        _, _, kmin, kmax2, ok = s.kinematic_domain(w / E, E, mu, u_perp=0.0)
        for a in range(grid.n_kperp):
            lo = np.maximum(grid.k_edges[a] ** 2, kmin ** 2)
            hi = np.minimum(np.minimum(grid.k_edges[a + 1] ** 2, kmax2), w ** 2)
            good = ok & (hi > lo) & (w < E - s.config.jet.thermalization.EMIN)
            acc[a, c] = good.mean()
    return acc


def run_events(s, emulator, args, E, pid, medium, rng):
    """Evolve the parent n_events times; return emitted (omega, k_perp) in the birth frame (+x)."""
    cfg = s.config.jet
    saved = (cfg.RAD_MODEL, cfg.COL_MODEL, cfg.tauf.VACUUM)
    cfg.tauf.VACUUM = False  # The target is the medium-induced spectrum alone
    cfg.RAD_MODEL, cfg.COL_MODEL = "tauf_aniso_nn", "None"
    orig_apply = s.parton_evolution._apply_released
    if not args.recoil:
        def _no_recoil(particle, released, momenta, coords):
            for k in released:
                momenta.append(k)
                coords.append(particle.coords_cart)
        s.parton_evolution._apply_released = _no_recoil
    omegas, kperps, n_per_event = [], [], []
    try:
        t0 = time.time()
        for ev in range(args.events):
            p = s.hard_particles.Particle(id=pid, px=E, py=0.0, pz=0.0, t=cfg.TAU_PROD, x=0.0, y=0.0, z=0.0,
                                          col=101, acol=(102 if pid == 21 else 0), tag=0, status=1)
            momenta, _, _ = s.parton_evolution.evolve_particle(p, medium, nn=emulator, rng=rng)
            n_per_event.append(len(momenta))
            for k in momenta:
                k = np.asarray(k, float)
                omegas.append(np.linalg.norm(k))
                kperps.append(np.hypot(k[1], k[2]))
            if ev == 0:
                print(f"    first event took {time.time() - t0:.2f}s")
    finally:
        cfg.RAD_MODEL, cfg.COL_MODEL, cfg.tauf.VACUUM = saved
        s.parton_evolution._apply_released = orig_apply
    return np.array(omegas), np.array(kperps), np.array(n_per_event)


def selfcheck(s, args):
    """Compare the deterministic T1 quadrature against flow-rad-nn's VEGAS T1 integrand at a few points."""
    I = s.integration
    kernel = ExplicitKernel(s, nq=args.nq, nphi=args.nphi)
    E, mu = args.E, s.pi.mu_DeBye(T=args.T)
    print(f"T1 self-check: deterministic quadrature vs VEGAS (u = 0, E = {E}, mu = {mu:.3f})")
    for x, k, L in [(0.05, 0.7, 1.0), (0.05, 2.0, 4.0), (0.2, 0.7, 4.0), (0.2, 3.0, 1.0)]:
        zf = L / HBARC
        mine = kernel.t1([x], [k], E, mu, 0.0, zf)[0, 0]
        I._t1_only_obj.set_params(x, k, 0.0, E, mu, 0.0, 0.0, zf)
        I._INTEG_2D_T1(I._t1_only_integrand, nitn=8, neval=40000)
        r = I._INTEG_2D_T1(I._t1_only_integrand, nitn=15, neval=40000)
        pull = (mine - r.mean) / r.sdev
        print(f"  x={x:<5} k={k:<4} L={L} fm: quad={mine:+.5e}  vegas={r.mean:+.5e} +- {r.sdev:.1e}  pull={pull:+.1f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--emulator", choices=["exact", "nn"], default="exact")
    ap.add_argument("--E", type=float, default=100.0, help="parent energy [GeV]")
    ap.add_argument("--T", type=float, default=0.30, help="brick temperature [GeV]")
    ap.add_argument("--L", type=float, default=4.0, help="brick length [fm]")
    ap.add_argument("--pid", type=int, default=21, help="21 (gluon) or 1 (quark)")
    ap.add_argument("--events", type=int, default=2000)
    ap.add_argument("--recoil", action="store_true", help="apply parent recoil (default off: exact Poisson regime)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--nq", type=int, default=64)
    ap.add_argument("--nphi", type=int, default=96)
    ap.add_argument("--nsub", type=int, default=64,
                    help="truth resolution: points across the k_perp range (2x across omega)")
    ap.add_argument("--nk", type=int, default=None, help="override jet.tauf.N_KPERP")
    ap.add_argument("--nw", type=int, default=None, help="override jet.tauf.N_OMEGA")
    ap.add_argument("--nksub", type=int, default=None, help="override jet.tauf.N_KSUB")
    ap.add_argument("--nwsub", type=int, default=None, help="override jet.tauf.N_WSUB")
    ap.add_argument("--plot", default=None, help="write a figure to this path")
    ap.add_argument("--selfcheck", action="store_true")
    args = ap.parse_args()

    s = _import_stack(need_nn=(args.emulator == "nn"))
    if args.selfcheck:
        selfcheck(s, args)
        return

    cfg = s.config.jet
    if args.nk is not None:
        cfg.tauf.N_KPERP = args.nk
    if args.nw is not None:
        cfg.tauf.N_OMEGA = args.nw
    if args.nksub is not None:
        cfg.tauf.N_KSUB = args.nksub
    if args.nwsub is not None:
        cfg.tauf.N_WSUB = args.nwsub
    rng = np.random.default_rng(args.seed)
    E, T, L, dt = args.E, args.T, args.L, cfg.DT
    CR = 3.0 if args.pid == 21 else 4.0 / 3.0
    mu = s.pi.mu_DeBye(T=T)
    n_steps = int(round(L / dt))
    z_steps = dt * np.arange(1, n_steps + 1)
    print(f"Brick: E={E} GeV pid={args.pid} T={T} GeV (mu={mu:.3f} GeV) L={L} fm, {n_steps} steps of {dt} fm, "
          f"RELEASE_PHASE={cfg.tauf.RELEASE_PHASE:.4f}, grid {cfg.tauf.N_KPERP}x{cfg.tauf.N_OMEGA} (k x omega), "
          f"{cfg.tauf.N_KSUB}x{cfg.tauf.N_WSUB} sub-slices, emulator={args.emulator}, recoil={args.recoil}")

    kernel = ExplicitKernel(s, nq=args.nq, nphi=args.nphi)
    if args.emulator == "exact":
        emulator = ExactEmulator(kernel)
    else:
        emulator = s.pi.RadiationEmulatorInference(
            model_file=os.path.join(ROOT, "flow-rad-nn", "data/radiation_emulator.pt"),
            device="cpu", compile=False, quiet=True)

    medium = Brick(T=T, L=L, dt=dt, tau0=cfg.TAU_PROD)

    def new_parent():
        return s.hard_particles.Particle(id=args.pid, px=E, py=0.0, pz=0.0, t=cfg.TAU_PROD, x=0.0, y=0.0, z=0.0,
                                         col=101, acol=(102 if args.pid == 21 else 0), tag=0, status=1)

    # ---- 1. Plumbing and discretization -------------------------------------------------------------------
    per_step = _per_step_counts(s, emulator, medium, new_parent, n_steps, dt, rng)  # (n_steps, n_k, n_w)
    sim_cum_steps = np.cumsum(per_step, axis=0)
    sim_cum = sim_cum_steps[-1]
    grid = s.pi.ShellAccumulator(new_parent(), rng=rng)

    N_mid = explicit_cumulative(s, kernel, grid, E, T, CR, [L])[0]
    print("\n[1a] Plumbing: step-summed accumulator vs explicit N_c(0, L), same cell rule")
    print(f"    total: accumulator {sim_cum.sum():+.6e}   explicit {N_mid.sum():+.6e}")
    print(f"    max |difference| / max |N_c| = {np.abs(sim_cum - N_mid).max() / np.abs(N_mid).max():.2e}"
          + ("   (expect ~1e-12 for the exact kernel)" if args.emulator == "exact" else "   (emulator error)"))

    print(f"\n    computing the cell-integrated truth (~{args.nsub} x {2 * args.nsub} points, {n_steps} intervals)...")
    t0 = time.time()
    N_cum = explicit_cumulative(s, kernel, grid, E, T, CR, z_steps, n_sub=args.nsub)  # (n_steps, n_k, n_w)
    N_L = N_cum[-1]
    scale = np.abs(N_L).max()
    print(f"    done in {time.time() - t0:.0f}s")
    print("[1b] Shell-grid discretization: accumulator vs cell-integrated N_c(0, L)")
    print(f"    total: accumulator {sim_cum.sum():+.4f}   cell-integrated {N_L.sum():+.4f}"
          f"   ({sim_cum.sum() / N_L.sum() - 1:+.1%})")
    print(f"    max |difference| / max |N_c| = {np.abs(sim_cum - N_L).max() / scale:.2e}")

    # ---- T234 share at u = 0 ------------------------------------------------------------------------------
    N_L_t1 = explicit_cumulative(s, kernel, grid, E, T, CR, [L], terms="t1", n_sub=args.nsub)[0]
    print("\n[u=0 kernel] textbook GLV (T1) vs full kernel (T1 + T234), integrated over the shell grid:")
    print(f"    signed N:   T1 {N_L_t1.sum():+.4f}   T1+T234 {N_L.sum():+.4f}   (T234 share {1 - N_L_t1.sum() / N_L.sum():+.1%})")
    print(f"    negative mass: T1 {-np.clip(N_L_t1, None, 0).sum():.4f}   T1+T234 {-np.clip(N_L, None, 0).sum():.4f}")

    # ---- 2. Algorithm expectation vs N=1 ------------------------------------------------------------------
    rel_pos, clip_neg, exit_pos, exit_neg = algorithm_expectation(grid, N_cum, z_steps, cfg.tauf.EXIT_RELEASE)
    expect = rel_pos + exit_pos
    print("\n[2] Algorithm expectation vs N=1 result N_c(0, L)")
    print(f"    N=1 signed total {N_L.sum():.4f} = released {rel_pos.sum():.4f} + exit {exit_pos.sum():.4f}"
          f" - clipped {clip_neg.sum():.2e} - exit negative {exit_neg.sum():.2e}")
    print(f"    fraction of released gluons that form only at exit: {exit_pos.sum() / expect.sum():.1%}")
    a = L / grid.tauf  # (n_k, n_w)
    edges = [0.0, np.pi, 2 * np.pi, 4 * np.pi, np.inf]
    print(f"    {'L/tau_f':>14} {'shells':>6} {'N=1 (signed)':>13} {'algorithm':>10} {'ratio':>7} {'shells exact':>13}"
          f" {'neg. removed':>13}")
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (a >= lo) & (a < hi) & (N_L != 0)
        if not m.any():
            continue
        exact_shells = np.isclose(expect[m], N_L[m], rtol=1e-10, atol=1e-14 * scale).mean()
        r = expect[m].sum() / N_L[m].sum() if N_L[m].sum() != 0 else np.nan
        removed = clip_neg[m].sum() + exit_neg[m].sum()
        print(f"    [{lo:5.2f},{hi:6.2f}) {m.sum():6d} {N_L[m].sum():13.4f} {expect[m].sum():10.4f} {r:7.3f}"
              f" {exact_shells:12.0%} {removed:13.2e}")

    # ---- 3. Monte Carlo vs the simulation's own expectation ------------------------------------------------
    print(f"\n[3] Monte Carlo: {args.events} events")
    omegas, kperps, n_ev = run_events(s, emulator, args, E, args.pid, medium, rng)
    obs, _, _ = np.histogram2d(kperps, omegas, bins=[grid.k_edges, grid.w_edges])
    acceptance = cell_acceptance(s, grid, E, mu, rng)
    r_pos_sim, _, e_pos_sim, _ = algorithm_expectation(grid, sim_cum_steps, z_steps, cfg.tauf.EXIT_RELEASE)
    exp_counts = args.events * (r_pos_sim + e_pos_sim) * acceptance
    m = exp_counts >= 5
    chi2 = ((obs[m] - exp_counts[m]) ** 2 / exp_counts[m]).sum()
    print(f"    gluons/event: observed {n_ev.mean():.4f} +- {n_ev.std(ddof=1) / np.sqrt(len(n_ev)):.4f}"
          f"   expected {exp_counts.sum() / args.events:.4f}")
    print(f"    Pearson chi2 = {chi2:.1f} for {m.sum()} shells with >= 5 expected (p ~ {_chi2_sf(chi2, m.sum()):.3f})")
    print(f"    var/mean of gluons per event = {n_ev.var(ddof=1) / max(n_ev.mean(), 1e-12):.3f} "
          "(1 for a Poisson process with fixed emitter)")
    if args.recoil:
        print("    (recoil on: deviations here measure the recoil effect, not an algorithm error)")

    if args.plot:
        _plot(args.plot, grid, N_L, N_L_t1, expect, exp_counts / args.events, obs / args.events, a)
        print(f"\nFigure written to {args.plot}")


def _per_step_counts(s, emulator, medium, new_parent, n_steps, dt, rng):
    """Per-step increments the simulation itself produces (phi-summed), shape (n_steps, n_k, n_w)."""
    parent = new_parent()
    acc = s.pi.ShellAccumulator(parent, rng=rng)
    out = np.zeros((n_steps, acc.n_kperp, acc.n_omega))
    for j in range(n_steps):
        before = acc.counts.sum(axis=1).copy()
        acc.accumulate(parent, medium, dt=dt, nn=emulator)
        parent.prop(dt=dt)
        out[j] = acc.counts.sum(axis=1) - before
    return out


def _chi2_sf(chi2, ndf):
    try:
        from scipy.stats import chi2 as c2
        return float(c2.sf(chi2, ndf))
    except Exception:
        return float("nan")


def _plot(path, grid, N_L, N_L_t1, expect, mc_expect, obs_per_event, a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, axis, centers, widths, label in [
            (axes[0], 0, grid.w, grid.dw, r"$\omega$ [GeV]"),
            (axes[1], 1, grid.k, np.diff(grid.k_edges), r"$k_\perp$ [GeV]")]:
        ax.step(centers, N_L.sum(axis) / widths, where="mid", label="N=1, T1+T234")
        ax.step(centers, N_L_t1.sum(axis) / widths, where="mid", ls=":", label="N=1, T1 only (GLV)")
        ax.step(centers, expect.sum(axis) / widths, where="mid", ls="--", label="algorithm on N=1 (no grid error)")
        ax.step(centers, mc_expect.sum(axis) / widths, where="mid", ls="-.", label="MC expectation (shell grid)")
        ax.errorbar(centers, obs_per_event.sum(axis) / widths, fmt="k.", label="Monte Carlo")
        ax.set_xscale("log"); ax.set_xlabel(label)
        ax.set_ylabel(r"$dN/d\omega$ [1/GeV]" if axis == 0 else r"$dN/dk_\perp$ [1/GeV]")
        ax.legend(fontsize=7)
    ax = axes[2]
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(N_L != 0, expect / N_L, np.nan)
    im = ax.pcolormesh(grid.w_edges, grid.k_edges, ratio, cmap="RdBu_r", vmin=0, vmax=2, shading="flat")
    cs = ax.contour(grid.w, grid.k, a, levels=[np.pi, 2 * np.pi, 4 * np.pi], colors="k", linewidths=0.8)
    ax.clabel(cs, fmt={np.pi: r"$\pi$", 2 * np.pi: r"$2\pi$", 4 * np.pi: r"$4\pi$"}, fontsize=8)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"$\omega$ [GeV]"); ax.set_ylabel(r"$k_\perp$ [GeV]")
    ax.set_title(r"algorithm / N=1, contours of $L/\tau_f$", fontsize=10)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


if __name__ == "__main__":
    main()
