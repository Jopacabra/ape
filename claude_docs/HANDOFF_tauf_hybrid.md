# Handoff: formation-time ordered radiation and the Pythia/GLV hybrid shower

Notes from a design session on the `jet_evolve` branch. They summarize what is implemented, the physics decisions
behind it, and known issues. This is a detailed reference. For an overview, the criteria for success and the open points,
see `tauf_hybrid_summary.md`.

The shower is judged by physics consistency, not by how closely it matches Pythia. Comparisons with Pythia below are
diagnostics.

## 1. What is implemented (patches applied in this order)

1. `ape-tauf_aniso_nn.patch`: `RAD_MODEL: "tauf_aniso_nn"`. `ShellAccumulator` in `plasma_interaction.py`.
2. `ape-tauf-edges-and-validation.patch`: sub-slice quadrature with exact kinematic edges (`N_KSUB`, `N_WSUB`), and
   `tests/validate_tauf_glv_brick.py`.
3. `ape-elastic-sampler.patch`, `ape-elastic-sampler-fix.patch`, `ape-elastic-cutoff-leading-log.patch`,
   `ape-elastic-exact-moments.patch`: `COL_MODEL: "flow_sampled"` (sampled kicks), `"flow"` (exact moments),
   `"flow_lla"` (original leading-log `drift_integrand` / `cet_integrand`; removed 2026-12-23).
4. `flow-rad-nn-harmonics-fix.patch` (in `flow-rad-nn`, no longer used): `compute_dNdxd2k_grid` on `main` summed only A0 over the
   `delta_z` sub-steps, so A1 and A2 (flow anisotropy of the radiation) were always zero.

Tests: see `CLAUDE.md`. Brick validation: `python tests/validate_tauf_glv_brick.py --nsub 32 --events 300` (~3.5 min).

## 2. Radiation: `tauf_aniso_nn`

- Each parton carries a cumulative first-order-opacity spectrum in fixed shells of (k_perp, phi, omega), in its
  **birth frame** (e_z = direction at birth). omega = x E (not x), so recoil does not move shells.
- Per step, the spectrum increment for [z, z + dz] (z = lab distance since birth) is added. phi is rotated into the
  birth frame by evaluating the spectrum at phi - psi (psi = angle of u_perp in the birth basis, turned with the parton for `FRAME` "step"). Only the azimuth is aligned:
  see "When the parent turns" below.
- The inputs of the spectrum are given in the frame where the fluid does not move along the parton (u_z = 0), as in the
  derivation (arXiv:2406.14628). With gamma = 1/sqrt(1 - u_z^2) and boost = gamma (1 - u_z): E' = boost E, z' = boost z,
  u_perp' = gamma u_perp, and rho(T) / sqrt(1 - u_perp'^2). The LPM phase is then the lab one, which the release clock
  uses, and phase and scattering rate do not depend on rapidity in a boost-invariant medium. Before this fix only E and
  the step length were boosted. This also applies to `aniso_NN`, so older results of both models are not comparable.
  In the 30-50% PbPb event (20 GeV p_T gluons, 3 paths), the expected N_1 went from 3.3-3.8 to 3.1-4.2 at eta = 0 and
  from 5.6-7.7 to 2.6-4.5 at eta = 2.4: the old excess at forward rapidity is gone. (Numbers from before the
  normalization fix above.)
- **Kinematic cuts at p.u** (2026-12-16). The limits on q, k_perp and x used E', which depends on the parton's rapidity: N_1 was
  23 - 30% too small at y = 2. They are now set by p.u = E' / sqrt(1 - u_perp'^2), the energy in the fluid's rest frame, as in the
  elastic model. Those on k_perp and x live in `radiation.py` (`cut_energy`, `kinematic_domain`), which is called with E',
  z' and u_perp'. All energies in the formula itself stay E'. k_perp < x p_T in the shells keeps the gluon on shell at
  rapidity 0, and so in the lab.
  With term 1 alone, N_1 varies by 4% with rapidity. With all terms it is up to 15% (p_T = 10 GeV), from the (k.u)^2 part of
  term 4, which is not Lorentz invariant. See `subeikonal_terms_and_frames.md`.
- osu-hydro writes the initial state twice with the same time. `plasma._read_osu_hydro` now drops the first copy, after
  checking that the two agree in the hot region. Before, the medium started one time step early (0.32 instead of 0.37 fm).
- **Normalization, fixed 2026-12-16** (commit 0a8a35e, `flow-rad-nn` 93eb56c). dN/(dx d^2k) = [C_R g^2 / (2 (2 pi)^3 x)]
  int dz rho int d^2q / (2 pi)^2 v^2 {T1 + ... + T4}, Eqs. 56 - 58 of arXiv:2406.14628. Before, the code had an extra
  1 / (x E), no 1 / (2 pi)^2, and the density of a single quark species. N_1 was GLV times 3.3 GeV / omega at T = 0.3 GeV:
  too many soft gluons, far too few hard ones. **All medium results from before, of `tauf_aniso_nn` and `aniso_NN`, have to
  be redone.**
- Scattering centres enter through the inverse mean free path of the radiated gluon, rho g^4 = 8 pi mu^2 / lambda_g, with
  quarks and gluons in the medium. The paper has quark centres only; a gluon centre counts 9/4 times as much. Radiation and
  elastic scattering then see the same medium. `TestNormalization` checks the result against N_0 times the scattering rate.
- **Direct integration instead of the network** (2026-12-17, `radiation.py`). With l = k - q the LPM phase l^2 z / (2 x E) does not
  depend on the angle between k and l, so the angle is integrated in closed form, including the limit on q. One integral over l is
  left per harmonic (96 Gauss-Legendre nodes). T2 - T4 factorize and were copied from `flow-rad-nn`. The z integral is exact for
  any step length, so the step does not have to be 0.1 fm.
  - Accuracy: with many nodes it agrees with a 2D integration over q to 2e-4 of T1. With the production nodes, the sum over
    a shell grid is off by less than 1e-3 and single points by typically 1e-3. The network was 1 - 9% off.
  - Speed per step, one thread: 4 - 5 ms on the full shell grid at 20 - 500 GeV, 2 ms on average in hydro. The network took 14 ms
    in hydro.
  - In the brick, the accumulated N_1 agrees with the independent 2D kernel to 3e-4.
  - There is no training domain any more. Radiation vanishes by itself below p.u = 2 sqrt(2) mu, where the limits on k_perp and x close,
    and comes back if p.u / mu rises again.
- A shell releases every `RELEASE_PHASE * tau_f` of path, tau_f = 2 omega / k_perp^2. Default 2 pi: at leading log
  in q/k the cumulative bracket F(a) = a(1 + cos a) - 2 sin a gains exactly +4 pi per 2 pi window; windows of pi
  alternate in sign. Release is Poisson in number; the window's probability is then zeroed and accumulation continues.
  Windows count from birth. Shells start with the medium, in the middle of a window (before 2026-12-16 the first one was
  released after a single step).
- **Emission point** (2026-12-16; since 2026-12-24 only of N_0, and of N_1 with `FRAME` "current" or "birth", see "When the parent turns"): c_1 tau_f after the window opened (since 2026-12-23 with the gluon's own tau_f, not that of the shell), on the parent's path (`ParentPath`), never before the
  shells start. Before, gluons appeared where the parent was at the release. With H, C, B = H - C and phi = (k - q)^2 z / (2 omega),
  the bracket of T1 is |B + C e^(-i phi)|^2 - H^2: emission before the scattering (C), around it (B), and their interference.
  Within a window the emission has no definite position. Beyond it the interference averages out, and what is left is new
  radiation within about tau_f of the scattering, and the kick of a vacuum gluon that the shower already has. Counting from
  birth in every window would put 40% of N_1 (100 GeV gluon, 4 fm, T = 0.3 GeV) many formation times too early.
  In that brick the scatterings lie on average 3.9 tau_f after the opening in window 1, and 3.1 - 3.4 tau_f in windows 2 - 4.
- **History:** the branching uses the parent's momentum at the emission point, and the momentum from there to the release is
  corrected for the recoil. The path and the kicks and radiation in between are not, an error of order x.
- **Recoil** (2026-12-17, `medium_recoil`). This is the recoil of N_1 alone. With vacuum radiation, hard process and centres take it up together since 2026-12-23
  (`recoil_schemes.md` section 7). An N_1 emission conserves the energy in the rest frame of the fluid where the gluon appears
  (the last fluid the parent has seen, if that is outside the medium). The parent keeps E - omega and the direction of p - k in that
  frame. This is boost invariant: p.u is conserved, and the centres take up a purely spatial momentum in their rest frame.
  - *Why.* All partons are on shell, so energy and three-momentum cannot both be conserved among them. Static centres decide which one:
    they take up momentum and no energy, as in the elastic scattering. They have to take up |q| = k_perp^2 / (2 x (1 - x) E)
    = 1 / ((1 - x) tau_f) along the parent, which is the longitudinal transfer of GLV. The choice above is the smallest possible |q|.
  - *Before,* the parent had p - k, and nobody paid for the difference. With `FRAME` "birth" it was larger still, since the gluon is
    emitted around an axis from which the parent may have turned away. Same brick as below (gluon, T = 0.3 GeV, 4 fm, u = 0, no N_0,
    `flow_sampled`, first generation, 500 events, in % of E):

    | E [GeV] | excess energy before: "birth" | "current" | now, both | parent's loss before: "birth" | "current" | now: "birth" |
    |---|---|---|---|---|---|---|
    | 3 | 25 +- 4 | 12 +- 1 | 1.5 | 0 | 8 | 10 +- 1 |
    | 5 | 32 +- 4 | 19 +- 1 | 0.6 | 18 | 23 | 36 +- 1 |
    | 10 | 29 +- 3 | 18 +- 1 | 0.1 | 34 | 39 | 47 +- 1 |
    | 30 | 21 +- 3 | 11 +- 1 | 0.01 | 42 | 43 | 52 +- 1 |

    What is left is the energy gain of `flow_sampled` (section 3). With `flow_sampled_exact` p.u is conserved to rounding (tested, with flow).
    The "now" columns leave out the 0 - 2% of parents that were thermalized.
  - *History.* The same centres take up the same gluon in the momenta held from the emission to the release, so the balance also
    holds for the parent at the release.
  - *Budget.* An emission is dropped (`rad_n_kin_lost`) if it leaves the parent less than sqrt(2) mu in that frame, then or at any time up to
    the release. The limits of the sampling say the same, but neglect the angles between p, k and u. Since 2026-12-23 an emission is drawn from the region open when
    its shell was filled, and dropped if recoil has closed that part. Before, it was drawn again within the shell.
  - *In the stored 30-50% event* (cascades of gluons with N_0, 50 / 10 GeV): the energy of all final partons goes from 0.99 to 0.94 / from
    0.95 to 0.84 of the initial one, the part within 0.4 of the axis from 0.74 to 0.73 / 0.48 to 0.46 (+- 0.016 each), and the number
    of partons from 11.4 to 10.7 / 4.4 to 4.0. The sum is not expected to be 1: thermalized partons lose their energy, flow adds and
    removes some in the lab, and N_0 adds some.
  - *N_0* conserved the three-momentum until 2026-12-23. *Not changed:* `aniso_NN`, which still does.
  - *Notation.* p, k, q and the fluid velocity v (`u` in the code) are 3-vectors, E = |p|, omega = |k|. Only p.u is a product of four-vectors,
    with u^mu = gamma (1, v): p.u = gamma (E - p.v), the energy in the fluid's rest frame. The centres give q^mu = p'^mu + k^mu - p^mu with
    q.u = 0: no energy in the rest frame, but q^0 = v.q in the lab. That is why the lab energy changes in a flowing medium.
  - *Compared with N_0.* The same rule, with the hard process in place of the centres. With p' = p - k instead, the energy of the partons would grow by
    omega + |p - k| - E ~ Q^2 / (2 E), with Q the mass of the pair: the k_perp^2 / (2 x (1 - x) E) that is now taken up as momentum.
  - *What is not sampled.* |q| is the smallest transfer that keeps all partons on shell, not the q of the scattering in the spectrum. The parent
    recoils against k_perp, and its transverse kicks come from the elastic model.
- **When the parent turns** (elastic kicks, recoil). The kicks turn the momentum in full 3D, step by step. The spectrum of each step is that of
  the current momentum, so its k_perp and phi are relative to the current direction. It is added to the shell with the same k_perp and omega.
  - *What this neglects.* If the parent has turned by the small angle theta (a 2-vector, the sum of Delta p_perp / E over kicks and recoils), then

        k_perp(birth axis) = k_perp(current axis) + omega theta  ~  k_perp + x Delta p_perp :

    a gluon with the fraction x of the momentum has the fraction x of the sideways momentum too. The shift is not applied, neither
    in the binning nor in the LPM phase, which takes the current k_perp for the whole time since birth. It is of order x, but small only if
    theta << k_perp / omega, the angle of the gluon. A small theta is not enough: with E = 10 GeV and Delta p_perp = 2 GeV, a gluon of 2 GeV is
    shifted by 0.4 GeV.
  - *`FRAME` "step" (default since 2026-12-24)* draws the step that an N_1 gluon comes from, in proportion to what each step since the last release has added to
    its cell. The gluon appears in that step, at a uniform time within it, around the parent's direction there. omega, k_perp and the number of gluons are those of the
    shells, as before.
    - This is the same as turning the spectrum of every step into a fixed frame and sampling the sum, at any angle, but the shells, their windows and the sum
      N_0 + N_1 stay relative to the parton, as the phase in the spectrum does. A fixed grid was tried in a prototype: turns of 17 - 34 degrees smear k_perp by 3 - 6%
      and put gluons below the Debye mass, and its shells would close on the k_perp from the birth axis, not the one in the phase.
    - It needs steps that add positive numbers. They do: their positive parts exceed the sum over a window by at most 0.5% (gluons of 5 - 50 GeV, 30-50% event).
      The negative ones are in the number of gluons, but cannot be drawn.
    - *Time and axis go together.* The gluon scatters by itself from its emission on. With the axis of the step but the time c_1 tau_f after the opening of the window, which
      is typically 1.2 tau_f earlier, the deflection in between would count twice.
    - *The price:* N_1 no longer follows the time rule of N_0, so the label that a gluon gets at random decides when it appears. The recoil is shared as before.
    - The azimuth of the flow is taken in the birth basis turned with the parton (`_transverse_axes`), which removes the error at large angles below.
    - *What stays small-angle:* the phase takes the current k_perp for the whole time since birth (above), and so does the spectrum itself. The parent's turn changes the phase
      less than the gluon's own rescattering, by about x, and that is beyond N=1.
    - *How far partons turn* (first-generation gluons, 30-50% event, N_0, `flow_sampled`, recoil, weighted with N_1, median / 90%). omega theta / k_perp is the neglected shift:

      | E [GeV] | since birth | omega theta / k_perp | emission ("current") to step | omega theta / k_perp |
      |---|---|---|---|---|
      | 5 | 13 / 32 deg | 0.39 / 1.0 | 2 / 21 deg | 0.06 / 0.65 |
      | 10 | 11 / 31 | 0.40 / 1.1 | 2 / 18 | 0.06 / 0.62 |
      | 20 | 12 / 30 | 0.49 / 1.3 | 2 / 12 | 0.06 / 0.49 |
      | 50 | 9 / 26 | 0.34 / 1.1 | 1 / 5 | 0.03 / 0.25 |

    - *Effect* (320 cascades of a gluon each, same event, "step" against "current"): N_1 gluons of the first parton appear later, at 1.9 instead of 0.6 fm (median, 10 GeV) and
      2.4 instead of 0.8 fm (40 GeV). Their number and energy, the leading parton and the energy within 0.4 rad do not change within errors (2 - 16%). The energy of all final partons is
      0.767 instead of 0.745 of E at 10 GeV and 0.856 instead of 0.839 at 40 GeV (+- 0.01), not significant. In the brick, see `brick_suite.md`.
  - *The other two set only the axis of the N_1 gluons.* "birth": the birth axis. "current": the gluon is turned once, by the
    minimal rotation from the birth axis to the parent's direction at the emission time (not at the release). Neither turns the spectrum
    of a step into a fixed frame. N_0, g -> q qbar included, is always emitted around the parent's direction at the emission.
  - *"current" is consistent too, "birth" is not.* The shells hold k_perp relative to the moving axis, so they move with the parton: "along
    the parent" and "transverse to it". "birth" reads them as shells around a fixed axis, without the shift.
    - What is left with "current" is the turning between a contribution and the emission, within one window. With "birth", the
      turning from birth to the emission comes on top.
    - N_0 + N_1 is sampled as one number, and each gluon is then assigned to one of them at random. With "birth", this decides its axis.
    - Around an outdated axis, p - k is too transverse: the parent turns too far, and the centres take up more than 1 / ((1 - x) tau_f).
    - GLV at N=1 does not decide: without turning the two are identical, and with it they differ by terms beyond N=1.
    - `FRAME` changes the medium events only (the pp reference has no N_1), so its effect does not cancel in medium / pp ratios.
  - *Not done:* fixed axes, with the shift in the binning and the phase int (k_perp - omega theta(t))^2 / (2 omega) dt, k_perp from the birth axis.
    This would resum part of the parent's broadening beyond N=1, and the shift depends on omega, so the grid in (k_perp, phi, x) would not do.
  - *Known error at large angles, with "current" and "birth".* psi comes from the projection of u_perp on the birth plane. Against the basis that turns with the
    parent it is off by order theta^2 (45 degrees become 47 at theta = 20 degrees, 63 at 60), and beyond 90 degrees the component in the
    plane of the turn changes sign. The flow asymmetry of N_1 is then wrong for strongly turned, mostly soft partons with "current".
    "step" projects on the birth basis turned to the current direction instead.
- **No clock reset** on emission (independent emission). The parent only recoils. Reset vs no reset is a model choice
  beyond the N=1 calculation; an angular-ordering hybrid (reset shells with theta < theta_emission) was discussed,
  not implemented.
- At medium exit all shells are flushed: positive part released, negative part recorded as `rad_neg_exit` (the
  coherent suppression of vacuum radiation). Negative probability in in-medium windows -> `rad_neg_clipped`.
- Shell quadrature: N_KSUB x N_WSUB sub-slices per shell, each weighted by its exactly allowed k_perp^2 fraction;
  release samples omega within the allowed range and k_perp within the allowed window. Remaining grid error about
  -6% (3x2) in a 4 fm brick, more than before the normalization fix because the spectrum is harder; the spectrum is largest at the hard edges k ~ mu and k ~ kmax(x).
- Particle diagnostics: `rad_N_released`, `rad_N_exit`, `rad_N_discarded`, `rad_neg_clipped`, `rad_neg_exit`,
  `rad_n_kin_lost`, `rad_turn_angle`.

Brick validation findings (100 GeV gluon, T = 0.3 GeV, L = 4 fm, u = 0), with the corrected normalization:
- N_1 = 3.8 gluons, of which 0.11 are negative probability left at exit.
- The algorithm reproduces the N=1 spectrum shell by shell wherever no window is negative, i.e. L >~ pi tau_f.
- 55% of released gluons form only at exit (2 pi tau_f > L). They never rescatter.
- At u = 0 the kernel is **not** textbook GLV: T3 + T4 survive as sin(omega_k z) terms (21% of the total, and they remove
  half of T1's negative region). *Settled:* they are Eq. 58 of the paper, reproduced by the code to 1e-7. They are
  sub-eikonal corrections from the double-Born diagrams, but not small in this kinematic range.
- Proven at N=1 for isotropic static V, integrated over the full k plane: dN/dx ∝ int d^2q V(q) Cin(q^2 z / 2xE) >= 0
  for every z. Negativity of the per-step rate in the old `aniso_NN` comes from the kinematic k_perp truncation at
  small L (made worse by the clock reset), not from medium suppression.

## 3. Elastic: `flow`, `flow_sampled`, `flow_sampled_exact`

**Since 2026-12-23 the coupling of the exchanged gluon runs** (`running_coupling.md`): sigma(q) ~ alpha_ex^2(q^2) / (q^2 + mu^2)^2, alpha_ex = min(alpha_s(q^2),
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
- **Cutoff, shared with the radiation** (2026-12-17): Q^2 = Q_FACTOR * energy * mu from `momentum_transfer_cutoff`, which also sets q_max
  of `radiation.spectrum`. `jet.elastic.CUTOFF_FRAME` sets the energy for both: "rest", E' = gamma (1 - u_z) E = p.u, or "lab", E.
  Kinematic motivation: -t < s ~ (6-8) E' T, i.e. Q^2 ~ (2.6-3.5) E' mu at g = 2. Chosen: Q_FACTOR = 3, rest frame. Before, the
  radiation had 3 (p.u) mu hard-coded. "lab" makes N_1 4% larger at y = 2 than "rest" (p_T = 10 GeV, no transverse flow).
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
  - *Expansion of the edge (corrected 2026-12-17).* `flow_sampled` uses q < Q (1 + Delta(Q)/2E), of first order like its kernel. Before, it used
    q^2 (1 - Delta/E) < Q^2 as if this were exact. Delta/E grows with q, so for b = u_perp Q / ((1 - u_z) E) > 0.38 that region has no upper
    end along the flow. The sampler ended it at an arbitrary bound, with a jump at b = 0.5. The exact mean drift is (1/2) M2, the moment
    "flow", at any energy (a boost of the mean kick in the rest frame). Drift of `flow_sampled` divided by it, at T = 0.3 GeV, u_z = 0:

    | E [GeV] | u_perp = 0.5, before | now | u_perp = 0.7, before | now |
    |---|---|---|---|---|
    | 2 | 1.49 | 1.01 | 1.25 | 1.03 |
    | 3 | 1.16 | 1.01 | 1.30 | 1.01 |
    | 5 | 1.10 | 1.00 | 1.32 | 1.00 |
    | 10 | 1.04 | 1.00 | 1.09 | 1.00 |
    | 20 | 1.01 | 1.00 | 1.03 | 1.00 |

    The excess of <q_perp^2> over mu^2 M2 at u_perp = 0.5 went from 36% to 5% at 2 GeV, and from 6% to 2% at 5 GeV. Results of `flow_sampled` from
    before this change have too much drift for partons below about 10 GeV in strong transverse flow. `flow` and `flow_sampled_exact` did not change.
  - *Why a centred disk in the lab is wrong.* In the rest frame the medium is isotropic, so the mean kick has no sideways part. With q < Q in
    the lab it has one, against the flow: 30% of the lab drift at 20 GeV (u_perp = 0.5, u_z = 0.3), compared with 1 +- 1% for "rest".
    An option "rest_perp" (the Q of "rest", but q < Q) existed for a short time and was removed for this reason. "lab" has the same defect.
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

### Overlap of N_1 with the elastic scattering of vacuum gluons (PINNED INDEFINITELY)

**The issue.** With H = k / k^2 and C = (k - q) / (k - q)^2, the GLV bracket of T1 is 2 [ |H - C|^2 + (C^2 - H^2) ] once the
gluon has formed. The first term is new (Gunion-Bertsch) radiation. The second moves vacuum gluons from k - q to k: it is
the elastic scattering of a vacuum gluon. The shower also emits that vacuum gluon as a particle, from Pythia or from N_0,
and the elastic model kicks it at the same rate. Its first kick is then counted twice.

**It is not N=2 rescattering.** `tests/validate_elastic_overlap_brick.py` counts the gluons that kicks move to another k_perp
shell, for a 100 GeV gluon, T = 0.3 GeV, L = 4 fm, 3.4 < omega < 21.5 GeV, L / lambda = 0.12 - 0.96:

- kicks on N_0 gluons scale as density^(0.96 +- 0.02): first order in opacity, like N_1. This is the double count.
- kicks on N_1 gluons scale as density^(1.80 +- 0.09): second order. These are legitimate rescattering.

**Size.** At first order in the density it moves 0.14 gluons between shells, 7% of N_1 (1.94 in this window): about -0.10 at
k_perp = 1.7 - 2.7 GeV and +0.07 at 1.0 - 1.7 GeV. The number of gluons does not change (-0.005 +- 0.04).

**Since 2026-12-16 gluons appear at c_1 tau_f (c_1 = 1) instead of pi tau_f**, so N_0 gluons are in the medium for longer.
Same brick, `--events 600 --scales 0.05 0.1`, gluons moved to a higher or lower shell per unit density:

| N_0 gluons appear at | moved between shells | gains only | share of N_1 (1.96) |
|---|---|---|---|
| pi tau_f (as before) | 1.07 +- 0.04 | 0.16 | 8% |
| tau_f (now) | 2.47 +- 0.06 | 0.36 | 19% |

It is still first order in the density, with power 0.95 +- 0.07. N_1 gluons scale with 1.9 +- 0.3. The numbers above are for pi tau_f.

**Decision (2026-12-16): pinned indefinitely, no correction.** The shower picture has to be consistent before anything is done
with the elastic scatterings. The problem stays documented, and its size should be watched: repeat
`tests/validate_elastic_overlap_brick.py` when the placement of gluons, the shells or the elastic model change. With the old
placement the effect was as large as the shell grid error. It no longer is.

A possible correction for later: subtract C^2 - H^2 after a shell's first release. It could create new negative windows.

**Not known yet:**
- Only one setup was tested. Longer paths and softer partons let more gluons form in the medium and should give more.
- The size is the linear term of a thin brick. At full density (L / lambda = 4.8) gluons are kicked several times.
- The analytic first-order formula gives 0.23 moved gluons instead of 0.14. Wide angles and the release of whole shells
  explain a part of this. The rest has not been traced.
- Gluons that Pythia made before tau_0 are in the medium from the start, and were not part of the test.

## 4. Hybrid vacuum shower handed from Pythia at tau_0 (implemented, off by default)

Pythia makes the radiation that forms before the medium's tau_0; the shells make the rest, with vacuum (N_0) and
medium-induced (N_1) radiation in the same shells so that they interfere. **All design decisions, their reasons and the
validation are in `claude_docs/tauf_vacuum_shower.md`.** In short:

- Switches: `jet.pythia.FSR_TAUF_VETO` and `jet.tauf.VACUUM`, both needed.
- Seam: an emission belongs to Pythia if x_birth^mu + 2 c_1 hbar c p_a^mu / Q^2 lies at proper time below tau_0. The veto
  and the fill use the same functions (`formation.py`). Never change one side alone.
- Every parton inherits limits on its N_0 from the branching that made it. N_1 is not limited.
- Coupling at the seam: N_0 runs with k_perp like Pythia (~0.25 at the tau_0 boundary for typical jets) and is therefore continuous with it. Since
  2026-12-23 the emission vertex of N_1 has the same coupling (`running_coupling.md`); it had a fixed g = 2 before.

### Baseline: the gap that the shells refill

`tests/validate_fsr_veto_pp.py`, 20k events per arm, 5.02 TeV, anti-kT R = 0.4, MPI on, c_1 = 1. Vetoed (tau_0 = 0.37 fm)
over unvetoed; statistical errors are about 0.01:

| jet p_T [GeV] | hadrons: mean mass | hadrons: multiplicity | partons: mean mass | partons: multiplicity |
|---|---|---|---|---|
| 40-60 | 0.92 | 0.91 | 0.46 | 0.35 |
| 60-100 | 0.91 | 0.88 | 0.54 | 0.32 |
| 100-160 | 0.90 | 0.84 | 0.61 | 0.29 |

- **Compare parton-level jets first.** String hadronization fills in most of the missing soft radiation, so the
  hadron-level gap is only 8-16% and agreement there says little. Agreement is not a target at either level.
- Hadron D(z) is ~10-25% low for z < 0.1 and high above z ~ 0.2 (a factor ~2 by z ~ 0.5 for the higher p_T bins).
- Mean p_T(jet) / p_T(parton) moves by 2% or less at hadron level.
- Sudakov check: the first allowed hard-system emission agrees to 0.5% in rate, but with a small significant excess in
  the vetoed arm (1.004 +- 0.0015). Expected sign if late recoil or late g -> q qbar in the unvetoed arm removes a few
  later-ordered early emissions; not checked separately.
- The script hadronizes inside `next()`. A separate `forceHadronLevel()` fails for ~6% of events with MPI on, because
  junctions from colour reconnection are lost (plain Pythia does the same).

Known limitation: Q^2 includes quark masses, so tau_f <= 2 E / m^2. Soft gluons off heavy quarks therefore look early and
stay with Pythia (for b quarks below ~20 GeV, all of them at 0.37 fm). Using Q^2 - m_a^2 would fix this. It changes under
0.1% of decisions for light partons, 4% for c and 10% for b.

## 5. Known issues outside this work

- `osg/image.def` clones the default branch with submodules at their pins, and `.gitmodules` uses an SSH URL that
  fails in a keyless build.
- `aniso_NN` passes |u_par| instead of the signed value to the boost E' = gamma(1 - u_z) E.
- Several `temp == np.nan` checks are always False (fixed in `collisional_delta` and the new code only).
- A Braaten-Thoma-style dE/dx function remains in `plasma_interaction.py`; no elastic model calls it.
