# Medium-induced radiation and elastic scattering: reference

How N_1 and the elastic scattering are implemented in `tauf_aniso`, and why. Current state, 2026-12-28. The name of the file is historical. Overview, criteria for success and decisions:
`tauf_hybrid_summary.md`. What is open: `open_points.md`.

## 1. Where to look

| Part | Code | Document |
|---|---|---|
| Shells, windows, release | `plasma_interaction.ShellAccumulator`, `LabShellAccumulator` | section 2 |
| Spectrum N_1 | `radiation.py`, `plasma_interaction.aniso_rad_dist` | section 2, `subeikonal_terms_and_frames.md` |
| Elastic scattering | `plasma_interaction.py`, block `flow_sampled` | section 3 |
| Couplings | `coupling.py` | `running_coupling.md` |
| Recoil | `medium_recoil`, `recoil_frame` | `recoil_schemes.md` |
| Position and direction of the gluons | `_source`, `_formation_time`, `_draw_vacuum`, `_phase_time` | `emission_position.md`, `turning_emitter.md` |
| Vacuum radiation, seam with Pythia | `vacuum_shower.py`, `formation.py`, `pythia.ApeUserHooks` | `tauf_vacuum_shower.md` |

Tests: see `CLAUDE.md`. Brick validation: `python tests/validate_tauf_glv_brick.py --nsub 32 --events 300` (~3.5 min).

## 2. Radiation: `tauf_aniso`

**Shells**
- Each parton carries a cumulative first-order-opacity spectrum in shells of (k_perp, phi, omega). omega = x E (not x), so recoil does not move shells.
- Per step, the spectrum for [z, z + dz] is added, z being the lab distance since birth, around the parton's direction in that step. With `FRAME` "birth" (default) it is
  turned into cells fixed in the lab, with its sign, and every cell counts its own phase relative to the turning parton (`turning_emitter.md`). `FRAME` "current" keeps everything relative to the parton. It neglects the
  shift omega theta between contributions, which has a median of 0.4 k_perp: a steady turn is followed only half as much.
- A shell releases every `RELEASE_PHASE * tau_f` of path, tau_f = 2 omega / k_perp^2. Default 2 pi: at leading log
  in q/k the cumulative bracket F(a) = a(1 + cos a) - 2 sin a gains exactly +4 pi per 2 pi window; windows of pi
  alternate in sign. Release is Poisson in number; the window's probability is then zeroed and accumulation continues.
- Shells start at the birth of the parton. With Pythia's shower they start with the medium, in the middle of a window.
- **No clock reset** on emission (independent emission). The parent only recoils. This is a model choice beyond the N=1 calculation.
- At medium exit all shells are flushed: positive part released, negative part recorded as `rad_neg_exit` (the
  coherent suppression of vacuum radiation). Negative probability in in-medium windows -> `rad_neg_clipped`.
- Shell quadrature: N_KSUB x N_WSUB sub-slices per shell, each weighted by its exactly allowed k_perp^2 fraction. The 3 x 2 of production lose about 6% of the gluons in a 4 fm brick, 3% of the
  energy (`brick_suite.md`).

**Spectrum**
- The inputs are given in the frame where the fluid does not move along the parton (u_z = 0), as in the
  derivation (arXiv:2406.14628). With gamma = 1/sqrt(1 - u_z^2) and boost = gamma (1 - u_z): E' = boost E, z' = boost z,
  u_perp' = gamma u_perp, and rho(T) / sqrt(1 - u_perp'^2). The LPM phase is then the lab one, which the release clock
  uses, and phase and scattering rate do not depend on rapidity in a boost-invariant medium.
- **Kinematic cuts at p.u** = E' / sqrt(1 - u_perp'^2), the energy in the fluid's rest frame, as in the elastic model. Those on k_perp and x live in `radiation.py` (`cut_energy`, `kinematic_domain`). All
  energies in the formula itself stay E'. With term 1 alone, N_1 varies by 4% with rapidity; with all terms by up to 15% (p_T = 10 GeV), from the (k.u)^2 part of
  term 4, which is not Lorentz invariant (`subeikonal_terms_and_frames.md`).
- **Normalization:** dN/(dx d^2k) = [C_R g^2 / (2 (2 pi)^3 x)] int dz rho int d^2q / (2 pi)^2 v^2 {T1 + ... + T4}, Eqs. 56 - 58 of arXiv:2406.14628, with g^2 and v^2 at the scales of `running_coupling.md`.
  `TestNormalization` checks it against N_0 times the scattering rate.
- **Scattering centres** enter through the inverse mean free path of the radiated gluon, with
  quarks and gluons in the medium. The paper has quark centres only; a gluon centre counts 9/4 times as much. Radiation and
  elastic scattering then see the same medium.
- **Direct integration** (`radiation.py`). With l = k - q the LPM phase l^2 z / (2 x E) does not
  depend on the angle between k and l, so the angle is integrated first, including the limit on q. One integral over l is
  left per harmonic (144 Gauss-Legendre nodes). T2 - T4 factorize. The z integral is exact for any step length.
  - Accuracy (fixed coupling): with many nodes 2e-4 of T1 against a 2D integration over q. With the production nodes, the sum over a shell grid is off by less than 1e-3, single points by typically 1e-3.
  - Accuracy (running coupling, 2026-12-29, two loops, `ALPHA_MAX` 0.25 - 0.65): the sum over the grid of `test_nodes_are_enough` is off by less than 2e-3, the sum of absolute errors by
    less than 4e-3. The angular integral is split where the exchange freezes, because the slope of the coupling in A1 jumps there. Without the split, A1 was off by up to 1.1e-2 in this range
    (4e-3 at 0.40), and more nodes in l did not help: three times as many still left up to 5e-3. Results from before the split were not repeated.
  - Radiation vanishes by itself below p.u = 2 sqrt(2) mu, where the limits on k_perp and x close, and comes back if p.u / mu rises again.
- At u = 0 the kernel is **not** textbook GLV: T3 + T4 survive as sin(omega_k z) terms (21% of the total, and they remove
  half of T1's negative region). They are Eq. 58 of the paper, reproduced by the code to 1e-7: sub-eikonal corrections from the double-Born diagrams, but not small in this kinematic range.

**Emission**
- **Position:** c_1 tau_f after the *source* of the gluon with c_1 = 0.6 (`emission_position.md`), on the parent's path (`ParentPath`).
  With H, C, B = H - C and phi = (k - q)^2 z / (2 omega), the bracket of T1 is |B + C e^(-i phi)|^2 - H^2: emission before the scattering (C), around it (B), and their interference.
  Beyond the first window the interference averages out, and what is left is new
  radiation within about tau_f of the scattering, and the kick of a vacuum gluon that the shower already has.
- **History:** the branching uses the parent's momentum at the emission point, and the momentum from there to the release is
  corrected for the recoil. The path and the kicks and radiation in between are not, an error of order x.
- **Recoil** (`medium_recoil`; shared with the hard process if there is vacuum radiation, `recoil_schemes.md` section 7). An N_1 emission conserves the energy in the rest frame of the fluid where the gluon appears
  (the last fluid the parent has seen, if that is outside the medium). The parent keeps E - omega and the direction of p - k in that
  frame. This is boost invariant: p.u is conserved, and the centres take up a purely spatial momentum in their rest frame.
  - *Why.* All partons are on shell, so energy and three-momentum cannot both be conserved among them. Static centres decide which one:
    they take up momentum and no energy, as in the elastic scattering. They have to take up |q| = k_perp^2 / (2 x (1 - x) E)
    = 1 / ((1 - x) tau_f) along the parent, which is the longitudinal transfer of GLV. The choice above is the smallest possible |q|.
  - *Budget.* An emission is dropped (`rad_n_kin_lost`) if it leaves the parent less than sqrt(2) times the lower limit of k_perp in that frame, then or at any time up to the release.
  - *Notation.* p, k, q and the fluid velocity v (`u` in the code) are 3-vectors, E = |p|, omega = |k|. Only p.u is a product of four-vectors,
    with u^mu = gamma (1, v): p.u = gamma (E - p.v), the energy in the fluid's rest frame. The centres give q^mu = p'^mu + k^mu - p^mu with
    q.u = 0: no energy in the rest frame, but q^0 = v.q in the lab. That is why the lab energy changes in a flowing medium.
  - *What is not sampled.* |q| is the smallest transfer that keeps all partons on shell, not the q of the scattering in the spectrum. The parent
    recoils against k_perp, and its transverse kicks come from the elastic model.
- **Particle diagnostics:** `rad_N_released`, `rad_N_exit`, `rad_N_discarded`, `rad_neg_clipped`, `rad_neg_exit`, `rad_n_kin_lost`, `rad_turn_angle`; for vacuum radiation see `hard_particles.Particle`.

**Findings in a brick** (100 GeV gluon, T = 0.3 GeV, L = 4 fm, u = 0, fixed coupling g = 2; with the running one see `brick_suite.md`)
- The algorithm reproduces the N=1 spectrum shell by shell wherever no window is negative, i.e. L >~ pi tau_f.
- 55% of released gluons form only at exit (2 pi tau_f > L). They never rescatter.
- Proven at N=1 for isotropic static V, integrated over the full k plane: dN/dx is proportional to int d^2q V(q) Cin(q^2 z / 2xE) >= 0
  for every z. Negative totals can only come from the limits on k_perp.

**Reading the hydro event.** osu-hydro writes the initial state twice with the same time. `plasma._read_osu_hydro` drops the first copy, after checking that the two agree in the hot region.

## 3. Elastic: `flow`, `flow_sampled`, `flow_sampled_exact`

**The coupling of the exchanged gluon runs** (`running_coupling.md`): sigma(q) ~ alpha_ex^2(q^2) / (q^2 + mu^2)^2, alpha_ex = min(alpha_s(q^2),
ALPHA_MAX). Both samplers draw trials at ALPHA_MAX and keep each with probability w = (alpha_ex(q^2) / ALPHA_MAX)^2. The bracket of a(q) gets the term
-d ln(alpha_ex^2) / d ln(q^2). The moments become M2 = int_0^{Q^2} dq^2 w q^2 / (q^2 + mu^2)^2, D_rest = M2 / 2, D_lab = D_rest - w(Q^2) Q^4 / (2 (Q^2 + mu^2)^2).
The formulas and numbers below are for a fixed coupling, w = 1.

Kernel of `flow_sampled` per scattering (SSV arXiv:2104.09513 B18, single on-shell parton as source, number distribution, i.e. with
the E_0/E_f factor):

    sigma(q)/sigma_0 [1 + a(q) cos phi],   a(q) = u_perp q (q^2 - mu^2) / ((1 - u_z) E (q^2 + mu^2))

- Transfer per kick: q_z = Delta - q^2/(2E(1 - u_z)), q^0 = Delta - u_z q^2/(2E(1 - u_z)), Delta = u_perp.q/(1 - u_z).
  The longitudinal transfer is required: a massless parton taking a transverse kick must change p_z to stay on shell
  (q^0 = 0 at u = 0). Both terms of <q^0> are O(perp^2/E); keeping both is consistent.
- Do NOT use the d ln f / dE term of SSV as a weight for a single parton: it is the energy transfer, applied as q_z.
  The spectrum-dependent drift of SSV Eq. (20) then emerges at fixed final energy, with f the INVARIANT spectrum.
- Rate per lab length: gamma (1 - u_z) / lambda, times the kept fraction of the cross section.
- **Cutoff, shared with the radiation:** Q^2 = Q_FACTOR * energy * mu from `momentum_transfer_cutoff`, which also sets q_max
  of `radiation.spectrum`. `jet.elastic.CUTOFF_FRAME` sets the energy for both: "rest", E' = gamma (1 - u_z) E = p.u, or "lab", E.
  Kinematic motivation: -t < s ~ (6-8) E' T, i.e. Q^2 ~ (2.6-3.5) E' mu at g = 2. Chosen: Q_FACTOR = 3, rest frame. "lab" makes N_1 4% larger at y = 2 than
  "rest" (p_T = 10 GeV, no transverse flow).
- **Tilt of the region (decided 2026-12-17: "rest"):** SSV (arXiv:2104.09513, Eq. 82) have v as a function of
  -t = q_perp^2 + q_z^2 - q_0^2. The cutoff is part of the potential, so it limits -t = q^2 (1 - Delta/E) < Q^2. This is Lorentz invariant
  and centred in the rest frame of the centres. In the lab it is a disk of q_perp whose centre is moved along the flow by
  delta = Q^2 u_perp / (2 (1 - u_z) E) = (Q_FACTOR/2) gamma u_perp mu: 0.6 GeV at u_perp = 0.5, u_z = 0, mu = 0.69 GeV, at any E.
  SSV use the cutoff only at leading log, q_max ~ sqrt(E mu), and do not specify its frame.
  - *Elastic drift.* Without flow the kicks cancel over angle, so the mean kick is only u_perp mu^2 / ((1 - u_z) E) * D, of order mu^2/E. The
    tilt adds hard kicks (q ~ Q) along the flow and removes them against it: pi Q^2 sigma(Q)/sigma_0 * delta = delta mu^2/Q^2, which is the same
    expression with D -> 1/2. They are rare, but large, and Q cancels. So the tilt is as large in powers of mu/E as the drift itself, and
    only lacks its logarithm: without it, the drift would be 0.60, 0.67 and 0.78 of its value at 5, 10 and 50 GeV (T = 0.3 GeV, u_perp = 0.5).
    <q_perp^2> does not change at this order.
  - *Expansion of the edge.* `flow_sampled` uses q < Q (1 + Delta(Q)/2E), of first order like its kernel. The unexpanded q^2 (1 - Delta/E) < Q^2 has no upper end along the
    flow for b = u_perp Q / ((1 - u_z) E) > 0.38. The exact mean drift is (1/2) M2, the moment "flow", at any energy. The drift of `flow_sampled` is within 3% of it at 2 GeV and above
    (T = 0.3 GeV, u_perp = 0.5 and 0.7), and <q_perp^2> within 5% of mu^2 M2 at 2 GeV, 2% at 5 GeV (u_perp = 0.5).
  - *Why a centred disk in the lab is wrong.* In the rest frame the medium is isotropic, so the mean kick has no sideways part. With q < Q in
    the lab it has one, against the flow: 30% of the lab drift at 20 GeV (u_perp = 0.5, u_z = 0.3), compared with 1 +- 1% for "rest".
    "lab" has the same defect, and so would the Q of "rest" with q < Q.
  - *Radiation.* It has q < Q. The tilt moves its edge by a term of order 1/(x E), like the flow corrections of the spectrum. But the q
    integral converges at q ~ mu, k, so the edge gives only ~ mu^2/Q^2 of them and is left out. Estimated from the boundary terms of
    d v^2/d q^2 at q = Q (E' = 5, 10, 50 GeV, 1 and 4 fm, u_perp = 0.5): no change of the yield and about 2% of the gluons' mean k_perp
    along the flow from T1 + T2, up to 2% of the yield from T3 (double Born, where the limit on q_z is not uniquely defined).
- The leading-log drift is reproduced only with Q_FACTOR = e^2 (lab frame), so the test of that limit pins e^2 itself.
- Exact moments ("flow"): D_rest = (1/2)[ln(1+xi) - xi/(1+xi)], D_lab = (1/2)[ln(1+xi) - xi(2xi+1)/(1+xi)^2],
  M2 = ln(1+xi) - xi/(1+xi). With Q_FACTOR = 3 in the rest frame, "flow" is within 0-20% of the leading log.
- **Validity:** with "rest" and Q_FACTOR = 3, Q reaches p.u at p.u = 3 mu. Below, kicks put partons off shell and the energy grows: +1.5%,
  +4.5% and +24% at 3, 2 and 1 GeV in 4 fm of static medium at T = 0.3 GeV. Use it with `jet.thermalization` (the default).

**`flow_sampled_exact`** has the same centres and cutoff, to all orders in q/E. In the fluid's rest frame the momentum is rotated and p.u
is conserved: d sigma / d|q|^2 ~ 1 / (|q|^2 + mu^2)^2, |q|^2 = -t = 2 (p.u)^2 (1 - cos theta) < min(Q^2, 4 (p.u)^2).

- Boost to the rest frame, rotate once per scattering (uniform azimuth), boost back (`boost_momentum`, `scatter_at_rest`).
- Mean per scattering, at any energy: <Delta p^mu> = mu^2 M2 / (2 (p.u)^2) [(p.u) u^mu - p^mu]. This is the mean of "flow" with "rest".
- Its first order in q/E is the kernel above, including Eq. (20) of SSV (tested). The sampled drift of `flow_sampled` is 14% larger at
  5 GeV and 2% at 20 GeV, from its second order (u = (0.5, 0, 0.3)).
- It goes beyond the accuracy of the radiation, which is expanded to first sub-eikonal order.

Common to all:
- No thermal-recoil (Braaten-Thoma) collisional energy loss, by design: it needs recoiling centres, which contradicts
  the static GW potential used in both the drift and the radiation. Its effect is absorbed into the fitted coupling.
- K_F_DRIFT scales only the flow-induced kernel term (D); it is not tuned separately from the coupling. With "flow_sampled_exact" it
  has to be 1 (`config.py` checks).

### Overlap of N_1 with the elastic scattering of vacuum gluons (left as it is, to be checked)

**The issue.** With H = k / k^2 and C = (k - q) / (k - q)^2, the GLV bracket of T1 is 2 [ |H - C|^2 + (C^2 - H^2) ] once the
gluon has formed. The first term is new (Gunion-Bertsch) radiation. The second moves vacuum gluons from k - q to k: it is
the elastic scattering of a vacuum gluon, the diagram in which the emitted gluon scatters. The shower also emits that vacuum gluon as a particle, and
the elastic model kicks it at the same rate. Its first kick is then counted twice.

**It is not N=2 rescattering.** `tests/validate_elastic_overlap_brick.py` (not in git, only in the user's checkout `ape`) counts the gluons that kicks move to another k_perp
shell, for a 100 GeV gluon, T = 0.3 GeV, L = 4 fm, 3.4 < omega < 21.5 GeV, fixed coupling:

- kicks on N_0 gluons scale as density^(0.96 +- 0.02): first order in opacity, like N_1. This is the double count.
- kicks on N_1 gluons scale as density^(1.80 +- 0.09): second order. These are legitimate rescattering.

**Size.** It depends on how early N_0 gluons appear. Gluons moved to a higher or lower shell per unit density:

| N_0 gluons appear at | moved between shells | gains only | share of N_1 (1.96) |
|---|---|---|---|
| pi tau_f | 1.07 +- 0.04 | 0.16 | 8% |
| tau_f | 2.47 +- 0.06 | 0.36 | 19% |

It changes the shape in k_perp, not the number of gluons (-0.005 +- 0.04). **Not measured with the present positions** (c_1 = 0.6 and the source of `emission_position.md`): c_1 makes it larger, the share of N_1 in the
source smaller. `brick_suite.md` counts all moves at full density, which is an upper limit.

**Decision:** no correction for now. The shower picture has to be consistent before anything is done
with the elastic scatterings. Repeat the script when the placement of gluons, the shells or the elastic model change.

*A possible correction:* subtract C^2 - H^2 after a shell's first release. It could create new negative windows.

*Not known:* longer paths and softer partons (should give more); the size at full density (L / lambda = 4.8), where gluons are kicked several times; why the analytic first-order formula gives 0.23 moved
gluons where 0.14 were found (wide angles and the release of whole shells explain a part).

## 4. Hybrid with Pythia's shower

In `tauf_vacuum_shower.md`: the idea and the switches in section 1, the seam in section 2, what the veto takes out and the shells refill in section 6. The mode has not been validated with the present settings, see `open_points.md`.
