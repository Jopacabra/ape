# Kinematic cuts, frames and the sub-eikonal terms of N_1

How the energy enters the N = 1 spectrum (arXiv:2406.14628, Eq. 56), which energy sets the kinematic cuts, and how the result
depends on the frame. The cuts on k_perp and x live in `radiation.py` (`cut_energy`,
`kinematic_domain`), the one on q in `plasma_interaction.momentum_transfer_cutoff`.

This replaces an earlier version, which argued that the sub-eikonal terms should contain p·u instead of E'. That was wrong, see
section 4.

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

## 3. Training data

Removed: the spectrum is integrated directly since 2026-12-17, so there is nothing to train (`HANDOFF_tauf_hybrid.md`, section 2).

## 4. Frame dependence of the formula itself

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

The earlier version saw only the sum, which is off by 1.03, 1.19 and 1.60 at u' = 0.3, 0.6 and 0.8, and corrected it by replacing
E' with p·u in the sub-eikonal terms. That compensates this one term by accident, and makes the flow-induced cos φ part too small.

**Effect on N_1**, largest change between y = 0 and y = 2 in a boost-invariant medium (T = 0.3 GeV, transverse flow 0 and ±0.5, from the
network used at that time):

| | p_T = 10 GeV | p_T = 50 GeV |
|---|---|---|
| T1 only | 4% | 4% |
| all terms | 15% | 10% |
| all terms except (**k**·**u**')² in T4 | 5% | 2% |

The last row was computed for transverse flow 0 and -0.5 at 10 GeV, and -0.5 at 50 GeV.

## 5. Open

- **The (k·u')² part of T4 (to be checked in the derivation).** It is the only part that does not transform correctly on average, and it
  gives a cos 2φ term that a boosted isotropic spectrum does not have at this order. It may cancel against a term (ε·u)² of
  another diagram. This is a guess. The code follows the paper.
- **The size of the cos φ term** has not been tested against a boost. This needs care: a transverse boost tilts the planes of constant z,
  which shifts the point where a displaced gluon meets a centre, at the same order in 1/(xE') as the term itself.
