"""
Subtraction of the soft background from a whole event, for jet observables: event-wide constituent subtraction (CS),
P. Berta, M. Spousta, D. W. Miller, R. Leitner, JHEP 06 (2014) 092, and P. Berta, L. Masetti, D. W. Miller, M. Spousta,
JHEP 08 (2019) 175, as fjcontrib's ConstituentSubtractor does with BackgroundRescalingYPhi. fjcontrib is compiled in the
env (libfastjetcontribfragile.so) but has no Python binding and no headers there, hence this implementation.

Ghosts on a grid in (y, phi) carry pT_g = rho(y, phi) A_g, with a background density modulated by the flow of the
background, rho(phi) = rho_0 [1 + sum_n 2 v_n cos n(phi - psi_n)]: without the modulation, the in-plane side of a jet
cone keeps more background than the out-of-plane side, which mimics a deflection towards the event plane. All pairs of a
particle i and a ghost k closer than max_distance in Delta R are taken in order of increasing pT_i^alpha Delta R_ik; each
moves min(pT_i, pT_k) from both. Particles left with no pT are removed; the others keep their rapidity, azimuth and mass.

Boost invariance: rho is taken independent of y, which holds for the 2+1D media within the rapidity range that frzout
samples (|y| < 2): the soft pT density is flat to a few % up to |eta| ~ 1.75 and falls beyond. Keep max_rap below that.
"""
import numpy as np
from scipy.spatial import cKDTree


def rapidity(px, py, pz, e):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 0.5 * np.log((e + pz) / np.maximum(e - pz, 1e-300))


def ghosts(max_rap, ghost_area=0.01):
    """Centres (y, phi) and area of a regular grid of ghosts covering |y| < max_rap, -pi < phi <= pi."""
    n_y = max(1, int(round(2 * max_rap / np.sqrt(ghost_area))))
    n_phi = max(1, int(round(2 * np.pi / np.sqrt(ghost_area))))
    dy, dphi = 2 * max_rap / n_y, 2 * np.pi / n_phi
    y = -max_rap + dy * (np.arange(n_y) + 0.5)
    phi = -np.pi + dphi * (np.arange(n_phi) + 0.5)
    Y, P = np.meshgrid(y, phi, indexing="ij")
    return Y.ravel(), P.ravel(), dy * dphi


class Background:
    """rho(y, phi) = rho_0 [1 + sum_n 2 v_n cos n(phi - psi_n)], y-independent. harmonics: {n: (v_n, psi_n)}."""

    def __init__(self, rho0, harmonics=None):
        self.rho0 = float(rho0)
        self.harmonics = dict(harmonics or {})

    def __call__(self, y, phi):
        mod = np.ones_like(np.asarray(phi, dtype=float))
        for n, (v, psi) in self.harmonics.items():
            mod = mod + 2 * v * np.cos(n * (np.asarray(phi) - psi))
        return self.rho0 * mod

    def scaled(self, rho0):
        """The same shape with another rho_0 (e.g. an event's own median estimate)."""
        return Background(rho0, self.harmonics)

    @classmethod
    def from_samples(cls, samples, max_rap, harmonics=(2, 4)):
        """
        Mean background of soft samples: pT per unit area in |y| < max_rap, and pT-weighted v_n, psi_n of all their
        particles there (the pT density is what the ghosts carry). samples: iterable of (px, py, pz, e, ...) arrays.
        """
        sum_pt, n_samples, q = 0.0, 0, {n: 0j for n in harmonics}
        for px, py, pz, e, *_ in samples:
            sel = np.abs(rapidity(px, py, pz, e)) < max_rap
            pt, phi = np.hypot(px[sel], py[sel]), np.arctan2(py[sel], px[sel])
            sum_pt += pt.sum()
            n_samples += 1
            for n in harmonics:
                q[n] += (pt * np.exp(1j * n * phi)).sum()
        if n_samples == 0 or sum_pt == 0:
            raise ValueError("no background particles")
        rho0 = sum_pt / n_samples / (2 * max_rap * 2 * np.pi)
        return cls(rho0, {n: (abs(q[n]) / sum_pt, np.angle(q[n]) / n) for n in harmonics})


def grid_median_rho(px, py, pz, e, max_rap, cell=0.55):
    """An event's own rho_0 from FastJet's GridMedianBackgroundEstimator on all its particles (robust against jets)."""
    import fastjet
    est = fastjet.GridMedianBackgroundEstimator(max_rap, cell)
    est.set_particles([fastjet.PseudoJet(*p) for p in zip(px, py, pz, e)])
    return est.rho()


def constituent_subtraction(px, py, pz, e, background, max_rap=1.6, ghost_area=0.01, max_distance=0.25, alpha=0.0,
                            return_index=False):
    """
    Event-wide constituent subtraction of background (a Background, or any rho(y, phi)) from the particles of one event.
    Particles outside |y| < max_rap are returned unchanged. Returns (px, py, pz, e) of the particles that keep some pT,
    and with return_index their indices in the input.
    """
    px, py, pz, e = (np.asarray(a, dtype=float) for a in (px, py, pz, e))
    pt = np.hypot(px, py)
    y, phi = rapidity(px, py, pz, e), np.arctan2(py, px)
    m2 = np.maximum(e ** 2 - pt ** 2 - pz ** 2, 0.0)
    inside = np.abs(y) < max_rap
    idx = np.flatnonzero(inside & (pt > 0))

    gy, gphi, area = ghosts(max_rap, ghost_area)
    gpt = background(gy, gphi) * area
    if np.any(gpt < 0):
        raise ValueError("negative background density: the modulation is larger than 1")

    # Pairs closer than max_distance: phi periodic (boxsize), y not (shift far apart from its period)
    box = [1e6, 2 * np.pi]
    tp = cKDTree(np.column_stack([y[idx] + max_rap + 1, np.mod(phi[idx], 2 * np.pi)]), boxsize=box)
    tg = cKDTree(np.column_stack([gy + max_rap + 1, np.mod(gphi, 2 * np.pi)]), boxsize=box)
    pairs = tp.sparse_distance_matrix(tg, max_distance, output_type="coo_matrix")
    i, k, dr = pairs.row, pairs.col, pairs.data
    order = np.argsort(pt[idx][i] ** alpha * dr if alpha else dr, kind="stable")

    p_left = pt[idx].copy()
    g_left = gpt.copy()
    for a, b in zip(i[order].tolist(), k[order].tolist()):
        pa, gb = p_left[a], g_left[b]
        if pa <= 0.0 or gb <= 0.0:
            continue
        if pa > gb:
            p_left[a] = pa - gb
            g_left[b] = 0.0
        else:
            p_left[a] = 0.0
            g_left[b] = gb - pa

    new_pt = pt.copy()
    new_pt[idx] = p_left
    keep = new_pt > 0
    mt = np.sqrt(m2 + new_pt ** 2)
    out_px = np.where(inside, new_pt * np.cos(phi), px)
    out_py = np.where(inside, new_pt * np.sin(phi), py)
    out_pz = np.where(inside, mt * np.sinh(y), pz)
    out_e = np.where(inside, mt * np.cosh(y), e)
    out = (out_px[keep], out_py[keep], out_pz[keep], out_e[keep])
    return out + (np.flatnonzero(keep),) if return_index else out


class Embedding:
    """
    The soft samples of one medium at a time, to embed hard events in: their background density (for CS), their event
    plane, and the oversample a hadronization is paired with. Keep one per worker process across files, so that each
    worker reads a soft file once.

    soft_file: None for hepmc_dir/s/<medium_id>.dat of each event (combine_events.SoftSamples), or one soft file for
    every event (e.g. more oversamples of the same hydro event, tools/resample_soft.py). The CS settings are those of
    constituent_subtraction; rho_mode "medium" takes rho_0 from the soft samples, "grid_median" each event's own
    (FastJet), with the shape of the samples' v_n (rho_harmonics) in both.
    """

    def __init__(self, hepmc_dir, soft_file=None, max_rap=1.6, ghost_area=0.01, max_distance=0.4, alpha=0.0,
                 rho_mode="medium", rho_harmonics=(2, 4)):
        from combine_events import SoftSamples
        self.soft = SoftSamples(hepmc_dir)
        self.soft_file = soft_file
        if soft_file is not None:
            self.soft.path = lambda _key: soft_file
        self.cs = dict(max_rap=max_rap, ghost_area=ghost_area, max_distance=max_distance, alpha=alpha)
        if rho_mode not in ("medium", "grid_median"):
            raise ValueError(rho_mode)
        self.rho_mode, self.rho_harmonics = rho_mode, tuple(rho_harmonics)
        self.key = None

    def settings(self):
        """For the stats of an analysis."""
        return dict(soft_file=self.soft_file, rho_mode=self.rho_mode, rho_harmonics=list(self.rho_harmonics),
                    **self.cs)

    def samples(self, event):
        """The soft samples (px, py, pz, e, m, pid) of the event's medium."""
        if self.soft_file is not None:
            key = self.soft_file
        else:
            key = event.attributes["medium_id"].astype(str)
        if key != self.key:
            self.key = key
            self.load(self.soft(key))
        return self.list

    def load(self, samples):
        """Called once per medium. Subclasses extend it."""
        self.list = samples
        max_rap = self.cs["max_rap"]
        self.background = Background.from_samples(samples, max_rap, self.rho_harmonics)
        self.psi2 = Background.from_samples(samples, max_rap, (2,)).harmonics[2][1]

    def partner(self, event, label, hadronization):
        """Index of the oversample a hadronization is embedded in, as combine_events.py --pairing one."""
        return (label + hadronization) % len(self.samples(event))

    def embed(self, event, px, py, pz, e, label, hadronization):
        """The hard particles together with the soft ones of their partner oversample."""
        sample = self.samples(event)[self.partner(event, label, hadronization)]
        return tuple(np.concatenate([a, s]) for a, s in zip((px, py, pz, e), sample[:4]))

    def subtract(self, px, py, pz, e):
        """Event-wide CS of the medium's background."""
        bg = self.background
        if self.rho_mode == "grid_median":
            bg = bg.scaled(grid_median_rho(px, py, pz, e, self.cs["max_rap"]))
        return constituent_subtraction(px, py, pz, e, bg, **self.cs)
