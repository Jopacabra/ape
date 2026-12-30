# Kinematic cuts, frames and the sub-eikonal terms of N_1

How the energy enters the N = 1 spectrum (arXiv:2406.14628, Eq. 56), which energy sets the kinematic cuts, and how the result
depends on the frame. The cuts on k_perp and x live in `radiation.py` (`cut_energy`,
`kinematic_domain`), the one on q in `plasma_interaction.momentum_transfer_cutoff`.

## 1. One frame for everything

The formula is derived in the frame where the fluid has no velocity along the parton. Primed quantities belong to it:

$$
E' = \gamma_z(1-u_z)\,E,\qquad z' = \gamma_z(1-u_z)\,z,\qquad u' = \gamma_z u_\perp,\qquad \rho' = \frac{\rho}{\sqrt{1-u'^2}},
\qquad \gamma_z = \frac{1}{\sqrt{1-u_z^2}} .
$$

**Every energy in the formula is E'**: in the phases z'/(xE'), and in the factor 1/(xE') of the sub-eikonal terms (T2, T3, T4 and the
flow part of T1). `radiation.spectrum` is called with E', z', u' and the cutoff q_max.

## 2. The cuts

The limits on q, k_perp and x are not part of the derivation. We impose them, and their effect must not depend on the frame. They are
therefore set by the invariant p·u, the parton's energy in the fluid's rest frame. Written in primed variables:

$$
p\cdot u = \frac{E'}{\sqrt{1-u'^2}},\qquad
q_{\max}^2 = 3\,(p\cdot u)\,\mu,\qquad
k_\perp^2 < \min(x,1-x)^2\,(p\cdot u)^2-\mu^2,\qquad
x > \frac{\sqrt2\,\mu}{p\cdot u} .
$$

For q_max this follows from its meaning: it comes from the energy of a collision with a scattering centre, s ~ p·P, and the centres
are at rest in the fluid. The elastic models take q_max from the same function. Its factor 3 is `jet.elastic.Q_FACTOR`, and
`CUTOFF_FRAME` "lab" replaces p·u by the lab energy E in both, which gives up the independence of the frame. q is transverse to the
parton, so its limit is the same in the lab and in the frame with u_z = 0.

With E' in the cuts, two partons of equal p_T in a boost-invariant medium got different limits: E' = p_T at y = 0, but 0.72 p_T at
y = 2. N_1 was 23 - 30% too small at y = 2. The k_perp and x window causes most of this, q_max very little.

The k_perp cut is invariant only on average over φ. The exact boosted edge depends on φ through **k**·**u**'/(xE'), which is not small
near k_perp ~ xE'. The small-angle formula is not reliable there anyway.

## 3. Frame dependence of the formula itself

A uniformly flowing medium is a boosted static one. The complete result at u' therefore has to be the boost of the complete static
result (Eq. 58, including its sine terms), though not of the standard GLV term alone. This can be tested for the average over φ: per
scattering centre, the sine terms at u' have to be √(1 − u'²) times those at u' = 0, with 1/(xE') in front. For large q_max:

| u' | required | T3 | (1 − u'²) part of T4 | (**k**·**u**')² part of T4, over T4 at u' = 0 |
|---|---|---|---|---|
| 0.3 | 0.954 | 0.954 | 0.954 | 0.047 |
| 0.6 | 0.800 | 0.800 | 0.800 | 0.225 |
| 0.8 | 0.600 | 0.600 | 0.600 | 0.533 |

T3 and the (1 − u'²) part of T4 transform correctly **with E'**. The GLV part of T1 does so exactly, and the flow terms average to zero.
The remaining (**k**·**u**')² part of T4 has no counterpart in the static result.

Replacing E' by p·u in the sub-eikonal terms would hide this in the sum (1.03, 1.19 and 1.60 times too large at u' = 0.3, 0.6 and 0.8), but only by accident, and it would make the flow-induced cos φ part too small.

**Effect on N_1**, largest change between y = 0 and y = 2 in a boost-invariant medium (T = 0.3 GeV, transverse flow 0 and ±0.5; computed
with a neural-network fit of the spectrum that was used before the direct integration):

| | p_T = 10 GeV | p_T = 50 GeV |
|---|---|---|
| T1 only | 4% | 4% |
| all terms | 15% | 10% |
| all terms except (**k**·**u**')² in T4 | 5% | 2% |

The last row was computed for transverse flow 0 and -0.5 at 10 GeV, and -0.5 at 50 GeV.

## 4. Open

- **The (k·u')² part of T4 (to be checked in the derivation).** It is the only part that does not transform correctly on average, and it
  gives a cos 2φ term that a boosted isotropic spectrum does not have at this order. It may cancel against a term (ε·u)² of
  another diagram. This is a guess. The code follows the paper.
- **The size of the cos φ term:** does it agree with a boost? Not tested. This needs care: a transverse boost tilts the planes of constant z,
  which shifts the point where a displaced gluon meets a centre, at the same order in 1/(xE') as the term itself.

## 5. Controls without flow: `jet.FLOW` "isotropic" and "none"

**"isotropic": no flow across the parton.** A control for what the flow does to directions (user, 2026-12-29: transverse means relative to the parton, one mode is enough, same `ALPHA_MAX`). Every parton sees the fluid move along
its own direction, with the same p·u as in the medium:

$$
u'_\parallel = \frac{1-r^2}{1+r^2},\qquad u'_\perp = 0,\qquad r = \frac{p\cdot u}{E} = \frac{1-u_z}{\sqrt{1-u_z^2-u_\perp^2}} .
$$

This removes the cos φ and cos 2φ terms of N_1 and the elastic drift. The rate of scatterings, q_max, the limits of section 2 and the threshold of thermalization depend on p·u only, and stay. One function,
`plasma_interaction.fluid_velocity`, gives the velocity to the radiation and to all elastic models.

**Why p·u and not u_z is kept** (Claude's proposal). u_perp is part of p·u through the Lorentz factor: u_perp = 0 at the same u_z lowers p·u by √(1 − γ_z² u_perp²), and with it the density ρ' and the
limits. Without any flow, p·u is larger in most places, because partons and fluid both move outwards. N_1 weighted with omega, relative to the full flow, at first order: 100 straight gluon paths in
`pbpb_30_50_cent_10k`, `ALPHA_MAX` 0.36, no recoil and no elastic scattering (2026-12-28):

| | p_T = 10 GeV, y = 0 | 50 GeV, y = 0 | 50 GeV, y = 1 |
|---|---|---|---|
| no flow | 1.76 ± 0.08 | 1.52 ± 0.05 | 2.20 ± 0.06 |
| u_perp = 0, same u_z | 0.92 ± 0.01 | 0.94 ± 0.01 | 0.73 ± 0.01 |
| u_perp = 0, same p·u ("isotropic") | 0.996 | 0.994 | 0.946 |
| the same, T1 only | | 1.000 | 1.000 |

The scatterings alone change less without flow (1.15 at y = 0): the number of gluons also grows with their phase space, k_perp < x p·u. What is missing in the third row comes from the sub-eikonal terms, as expected from
the (**k**·**u**')² part of T4 (section 3), which is not Lorentz invariant.

**In the full shower** (`config.yml`, `ALPHA_MAX` 0.40, 136 hard events at pTHat 50 - 100 GeV in `pbpb_30_50_cent_10k`, paired, partons, unweighted; 2026-12-29): the partons that did not thermalize within R < 0.4 of a hard
parton keep 0.531 ± 0.015 of its p_T with the full flow and 0.526 ± 0.017 with "isotropic", difference -0.005 ± 0.019. The leading parton in it has 0.326 ± 0.015 and 0.331 ± 0.015. Too few events to see a deflection in either. R_AA
of hadrons was not compared.

**Limits.** It is a control and not a medium: two partons at one point see different fluids. Asymmetries from the geometry (path length) remain. Thermalized partons still move with the real fluid, see
`production_analysis_notes.md`. And p·u is that of the full flow, so it still depends on the parton's direction relative to the flow, by 3 - 8% across a jet (user's plan, 2026-12-30): the partons on the side that moves
along the flow scatter and radiate less.

**"none": no transverse flow at all** (user, 2026-12-30). It should leave only the geometry: path length, temperature and time. `plasma_interaction.medium_velocity` sets u_x = u_y = 0 and keeps u_z.
`fluid_velocity` then maps this as above, to a velocity along the parton with the p·u of (0, 0, u_z). The rate of scatterings, q_max, the limits of section 2 and the threshold of thermalization follow
from that p·u. In a boost-invariant medium it is p_T cosh(y − η_s), for any azimuth.
- **The longitudinal expansion stays** (proposed in the user's plan, left to Claude to decide). With the fluid fully at rest, p·u = p_T cosh y, and the quenching would depend on the rapidity of the jet (second table
  below). The expansion does not depend on the azimuth, so it cannot make an asymmetry in it.
- **It is mapped along the parton too,** as in "isotropic", so there is no push along the beam either.
- **Thermalized partons** stay at their transverse position, and their thermal momentum is boosted by u_z only (`thermal_direction.md`).
- **Unchanged:** the temperature of the medium, which has cooled with its transverse expansion, and the soft event. So this is a control too, and no solution of hydrodynamics.
- **Only in a boost-invariant medium** (2+1D hydro) is u_z the same at every x and y. In 3+1D its dependence on them stays.

*Dependence on the azimuth* (2026-12-30, `config.yml`, `ALPHA_MAX` 0.40): number of gluons in N_1 of a gluon with p_T = 20 GeV, y = 0, on a straight path from the centre of `pbpb_30_50_cent_10k`, at 0 / 45 / 90 degrees. For the last
column the temperature is averaged over the azimuth, so that only the flow depends on it. "full" is within 0.3% of "isotropic".

| | N_1 | mean p·u [GeV] | N_1, averaged temperature |
|---|---|---|---|
| "isotropic" | 2.82 / 3.45 / 3.82 | 12.5 / 13.7 / 14.8 | 2.74 / 3.38 / 3.91 |
| "none" | 8.61 / 8.42 / 7.76 | 20.0 / 20.0 / 20.0 | 8.16 / 8.16 / 8.16 |

`tests/test_tauf_radiation.py` (`TestNoTransverseFlow`) checks this in analytic media, and that "isotropic" fails it.

*How much more it radiates* (2026-12-30, same event and settings): N_1 weighted with omega, relative to the full flow, on 60 straight gluon paths from random points (T^6) in random directions, no recoil and no elastic scattering:

| | p_T = 10 GeV, y = 0 | 50 GeV, y = 0 | 50 GeV, y = 1 |
|---|---|---|---|
| "none" | 1.71 ± 0.08 | 1.50 ± 0.05 | 1.41 ± 0.04 |
| fluid at rest, also along the beam | 1.71 ± 0.08 | 1.50 ± 0.05 | 2.05 ± 0.06 |

The number of gluons grows more, by 1.7 - 2.0 with "none". The coupling therefore has to be fitted again (`running_coupling.md` section 7).
