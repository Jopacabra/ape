# A formation-time ordered jet shower built on first-order GLV

An overview for colleagues: what the model is, why we built it, how closely it corresponds to analytic GLV, and where it stops
being reliable. It describes the code in APE as of 28 December 2026 (branch `tauf_shower`). The brick numbers of section 4 were made on 17 - 22 December with a fixed coupling,
$g = 2$, for the radiation of one fixed emitter; `brick_suite.md` has the current ones.

## 1. Summary

We built a parton shower for jets in a quark-gluon plasma in which vacuum and medium-induced radiation come from the same kind of
calculation, a single emitter at first order in opacity (GLV, N = 1). Both are ordered by the same clock, the formation time.

- **All radiation is made by our shower**, starting from the partons of the hard scattering. Each parton carries a table of how many gluons it is expected to radiate, in cells of
  transverse momentum, azimuth and energy. The table holds the vacuum spectrum $N_0$ and collects the medium-induced spectrum $N_1$
  along the parton's path. A cell is turned into actual gluons only once they have had time to form.
- **Elastic scattering** acts on every parton in between, with the same scattering centres as the radiation.
- **A second mode** leaves the radiation that forms before the medium exists to Pythia (section 3.4). It needs work at present.

For a fixed emitter in a uniform brick, the mean number of gluons the shower emits **equals the N = 1 result exactly, cell by cell,
wherever the accumulated probability is positive**. The exception is gluons that would need longer than the medium to form. There
N = 1 GLV is negative, and a Monte Carlo cannot emit a negative number of gluons. Section 4 quantifies this.

**Status:** the radiation algorithm is validated in a brick, and the coupling to the medium has a preliminary fit to $R_{AA}$. A large production with the current code is still to be made (section 7).

## 2. Why we built it

GLV gives a spectrum: the mean number of gluons radiated over a whole path, including interference with the radiation from the hard
production itself. A shower needs a sequence of emissions at definite places. Going from one to the other raises three problems.

1. **A spectrum is not a rate.** The N = 1 spectrum can be differentiated with respect to path length, but the result is not a
   probability per unit length. In parts of phase space it oscillates and is negative, because a gluon that has not formed yet still
   interferes with its source. Sampling it step by step forces a decision before the interference is complete. Our earlier model did
   this, and also restarted the interference at every emission, which suppresses all later radiation.
2. **Negative contributions have a meaning.** Negative $N_1$ is the medium *suppressing vacuum radiation*. If the vacuum shower is
   finished before the medium acts, there is nothing left to suppress, and the negative part can only be discarded.
3. **Vacuum and medium radiation overlap in time.** Much of a jet's vacuum shower forms inside the medium. Adding medium radiation
   on top of a complete vacuum shower ignores that, and gives late vacuum gluons no consistent place in the medium.

Ordering both kinds of radiation in formation time addresses all three.

We judge the model by physics consistency: correct limits, no double counting, conservation laws and frame independence. We compare
with Pythia to find errors, but do not tune to it.

## 3. The model

### 3.1 What happens to an event

1. Pythia generates the hard scattering, of light quarks, gluons and photons. Its own shower, initial-state radiation and multiparton interactions are off.
2. Each parton gets its table of cells, filled once with $N_0$. The cells collect $N_1$ once the medium exists, at $\tau_0$ (0.37 fm in our PbPb setup). Radiation that forms earlier is pure
   vacuum radiation.
3. The parton moves through the hydrodynamic medium in steps of 0.1 fm. Each step adds the local $N_1$ to the cells and applies
   elastic kicks.
4. When a cell's gluons have had time to form, their number is drawn from a Poisson distribution and the cell is emptied. The gluons
   start where they formed, earlier on the parent's path, and the parent recoils. Every emitted parton gets its own table and is evolved
   in the same way.
5. A parton that has become soft in the rest frame of the fluid thermalizes: it moves with the fluid to the end of the medium.
6. When a parton leaves the medium, all remaining cells are released. Hadronization follows.

For the pp reference, the same partons go through the same vacuum shower without a medium. Errors of the shower model then largely
cancel in ratios such as $R_{AA}$.

### 3.2 Medium-induced radiation

$N_1$ follows arXiv:2406.14628, which extends N = 1 GLV to a flowing medium and includes sub-eikonal corrections. Its leading term
is GLV (section 4.1). All but one of the
integrals are done in closed form, so it is evaluated directly during event generation (`radiation.py`).

- **Formation time:** $\tau_f = 2\omega/k_\perp^2$, with $\omega = xE$ the gluon's energy.
- **Release:** a cell is released every $2\pi\tau_f$ of path (section 4.3 explains why).
- **Position:** the gluon appears $c_1\tau_f$ after its source ($c_1 = 0.6$), on the parent's recorded path. The source of $N_1$ is the centre of the window's
  scattering centres, that of $N_0$ the creation of the parton (`emission_position.md`). The release only decides that there is an emission.
- **Direction:** when the parent turns, every step adds its radiation around the parent's direction in that step, in cells that are fixed in the lab.
  $N_0$ follows the parent until it forms.
- **Recoil:** in the fluid's rest frame, the parent loses exactly the gluon's energy. The scattering centres are static, so they absorb the
  momentum that is left over, about $1/\tau_f$, but no energy. Elastic scattering follows the same rule. For vacuum radiation, the hard process takes the place of the
  centres. $N_0$ and $N_1$ interfere, so every emission shares its recoil between the two, in proportion to $N_0 : N_1$ in its cell.
- **No reset:** an emission changes the parent's momentum but does not restart its interference. Emissions are independent.
- **Cells are fixed in $\omega$**, not $x$, so recoil does not move gluons between cells.
- **Flow:** the spectrum is evaluated in the frame where the fluid has no velocity along the parton. Transverse flow makes the
  radiation anisotropic.
- **Scattering rate:** the inverse mean free path $1/\lambda_g$ of the radiated gluon on thermal quarks and gluons, with Debye mass
  $\mu = gT\sqrt{1+N_f/6}$, $N_f = 2$.
- **Coupling:** one running coupling at two loops, $\alpha_s(M_Z) = 0.118$, at every vertex. At the emission it depends on the gluon's $k_\perp^2$, as in $N_0$. The exchange with the medium has
  $\alpha_s(q^2)$, frozen at $\alpha_{\max}$ (`ALPHA_MAX`), the free parameter of the model (`running_coupling.md`).

### 3.3 Vacuum radiation

$$
\frac{dN_0}{dx\,dk_\perp^2} = \frac{\alpha_s(k_\perp^2)}{2\pi}\,\frac{P(x)}{k_\perp^2}
$$

- $P(x) = 2C_R/x$, the soft limit, as in $N_1$. Both spectra are then the same approximation, and $N_1$ moves exactly the gluons that $N_0$ contains. For the emission of a quark this
  overestimates hard gluons. $g\to q\bar q$ has no soft limit and is left out. (The mode with Pythia's shower uses the full kernels.)
- The coupling runs with $k_\perp$, which needs a lower limit, 0.65 GeV. In the medium, both spectra end at the larger of this and $\mu$. Vacuum gluons below $\mu$ wait until the medium has cooled.
- $N_0$ is released with the first window, as the sum $N_0+N_1$. Negative $N_1$ then removes real vacuum gluons.
- Each new parton is a complete GLV emitter from its birth, with full $N_0$ and $N_1$. That its own branching took time is a known limitation
  of iterating a single-emitter calculation.

### 3.4 Optional: Pythia's shower before the medium

In this mode, an emission belongs to Pythia if it forms before $\tau_0$, and to our shower otherwise. It forms at

$$
x^\mu_{\rm form} = x^\mu_{\rm birth} + \frac{2\hbar c\,p^\mu}{Q^2},
$$

with $p^\mu$ and $Q^2$ the momentum and virtuality of the branching pair. The cut is made in proper time, so it does not depend on
rapidity. Pythia's veto and our fill use the same code, because any difference would count emissions twice or leave a gap. The mode has not been validated with the present settings (`open_points.md`).

### 3.5 Elastic scattering

Partons receive sampled kicks from static screened (Gyulassy-Wang) centres, including the first-order effect of flow. Centres,
cross sections and upper limit on the momentum transfer match the radiation. Because the centres are static, there is no collisional energy
loss to recoiling medium partons.

### 3.6 Computing cost

A dijet in 30 - 50% PbPb takes a few seconds on one core, most of it for $N_1$. The pp reference takes much less.

## 4. Correspondence to analytic GLV

### 4.1 The spectrum is GLV, plus sub-eikonal corrections

For a medium at rest, the leading term (T1 below) is the N = 1 GLV spectrum for massless partons:

$$
x\frac{dN_1}{dx\,d^2k} = \frac{C_R\alpha_s}{\pi^2}\int\!\frac{dz}{\lambda_g(z)}\int\! d^2q\;
\frac{\mu^2}{\pi(q^2+\mu^2)^2}\;\frac{2\,\mathbf k\cdot\mathbf q}{k^2(\mathbf k-\mathbf q)^2}
\left[1-\cos\frac{(\mathbf k-\mathbf q)^2 z}{2xE}\right]
$$

Here $z$ is the distance from the production point and $\mathbf q$ the momentum transfer. The density along the path is the local one,
not an assumed profile. With $\mathbf H = \mathbf k/k^2$ and $\mathbf C = (\mathbf k-\mathbf q)/(\mathbf k-\mathbf q)^2$, the middle
factor is

$$
\frac{2\,\mathbf k\cdot\mathbf q}{k^2(\mathbf k-\mathbf q)^2} = |\mathbf H-\mathbf C|^2 + \left(C^2-H^2\right).
$$

The first part is new (Gunion-Bertsch) radiation. The second moves vacuum gluons from $\mathbf k-\mathbf q$ to $\mathbf k$ and has
either sign. It is why GLV can be negative, and why $N_0$ and $N_1$ belong in the same cells.

**Normalization check.** We compared the code's T1 with an independent evaluation built only from the vacuum spectrum and the elastic
scattering rate. At four points in $(\omega, k_\perp)$, for quark and gluon parents, they agree to about $10^{-4}$ or better.

### 4.2 Analytic limits

Both limits follow from the formula above when $\mathbf k$ and $\mathbf q$ are unrestricted.

**The total number of gluons is positive.** Integrating over all $\mathbf k$ gives

$$
\frac{dN_1}{dx} = \frac{2C_R\alpha_s}{\pi x}\int\!\frac{dz}{\lambda_g}\int\! d^2q\,\frac{\mu^2}{\pi(q^2+\mu^2)^2}\;
{\rm Cin}\!\left(\frac{q^2z}{2xE}\right) \ge 0, \qquad {\rm Cin}(t)=\int_0^t\!\frac{1-\cos s}{s}\,ds .
$$

Every path element contributes positively. Medium suppression only moves gluons in $k_\perp$. A negative *total* at a given $x$ can
come only from the limits on $k_\perp$.

**The $L^2$ law.** For $\mu^2L/(2xE)\ll1$ and constant density,

$$
\frac{dN_1}{dx}\to\frac{C_R\alpha_s}{4}\,\frac{\mu^2L^2}{\lambda_g}\,\frac{1}{x^2E}
\qquad\Rightarrow\qquad
\Delta E \simeq \frac{C_R\alpha_s}{4}\,\frac{\mu^2L^2}{\lambda_g}\,\ln\frac{E}{\mu},
$$

the asymptotic GLV energy loss. The approach to this limit is slow. For $E = 100$ GeV and $T = 0.3$ GeV:

| $\mu^2L/(2xE)$ | 0.04 | 0.12 | 0.24 | 0.97 | 2.4 |
|---|---|---|---|---|---|
| $dN_1/dx$ over the asymptotic form | 0.96 | 0.91 | 0.86 | 0.68 | 0.51 |

The shower uses the full integral with finite limits, so it should not be expected to follow the asymptotic law at realistic energies.

### 4.3 From the spectrum to emissions

At first order in opacity, $N_1$ is a sum over scattering centres along the path. Adding it up step by step is therefore exact, and the
only question is when to turn the sum into gluons.

For small momentum transfers, the accumulated content of a cell follows

$$
F(a) = a\,(1+\cos a) - 2\sin a,\qquad a = L/\tau_f .
$$

- Below $a = \pi$ it is negative, with its minimum at $a = 2.33$. The gluon has not formed and the medium suppresses it.
- $F(\pi) = 0$.
- $F$ grows by exactly $4\pi$ in every window of $2\pi$. Windows of $\pi$ alternate in sign.

This fixes the release schedule: every $2\pi\tau_f$.

If no window is negative, the released windows add up to $N_1(0, L)$ in every cell. The mean spectrum is then N = 1 GLV, whatever the
schedule. The schedule decides only whether negative windows occur, and in which window a gluon appears.

### 4.4 Test in a brick

The setup is the one GLV assumes: a fixed emitter, no recoil and no elastic scattering, in a uniform medium at rest. We use a 100 GeV
gluon, $T = 0.3$ GeV ($\mu = 0.69$ GeV, $\lambda_g = 0.84$ fm), $L = 4$ fm, and an independent 2D integration of the spectrum (the "exact kernel").

| Question | Result |
|---|---|
| Does step-by-step accumulation equal the one-shot integral? | Yes, to $3\times10^{-4}$, the accuracy of the integration in `radiation.py` |
| Does the release schedule reproduce N = 1 for $L/\tau_f > \pi$? | Yes, exactly, in all 60 cells |
| And for $L/\tau_f < \pi$? | No: 0.35 gluons instead of 0.23, because negative cells are cut to zero |
| Total number of gluons | 3.90 instead of 3.78 (+3%) |
| Error from the finite size of the cells | -2.9% |
| Do sampled events follow the expectation? | Yes: 3.79 ± 0.04 gluons per event, 3.78 expected; $\chi^2$ = 63 for 60 cells |

55% of the gluons are released only on leaving the medium, because $2\pi\tau_f$ exceeds the path length. Those that
appear inside the medium still scatter.

The next table varies the path length for the same gluon and temperature, for T1 alone (textbook GLV) and for the full spectrum:

| $L$ [fm] | $N_1$: T1 | $N_1$: full | Number, shower / N=1: T1 | full | Energy, shower / N=1: T1 | full |
|---|---|---|---|---|---|---|
| 1 | 0.09 | 0.42 | 1.82 | 1.02 | 2.26 | 1.13 |
| 2 | 0.68 | 1.28 | 1.20 | 1.03 | 1.54 | 1.16 |
| 4 | 3.00 | 3.78 | 1.08 | 1.03 | 1.29 | 1.15 |
| 6 | 6.38 | 7.26 | 1.05 | 1.02 | 1.20 | 1.12 |
| 8 | 10.5 | 11.5 | 1.03 | 1.02 | 1.15 | 1.10 |

**The gluon number is reproduced much better than the radiated energy.** The negative cells hold few gluons, but energetic ones, since
long formation times mean large $\omega$. With medium radiation alone, the shower overestimates the radiated energy at 100 GeV by
10 - 16%. At 20 GeV the excess is about 3% at 2 fm and below 2% from 4 fm on.

### 4.5 What vacuum radiation in the same cells changes

With $N_0$ present, the negative $N_1$ has something to act on. The excess in radiated energy, relative to the energy in $N_1$ (full
spectrum, 100 GeV), becomes:

| $L$ [fm] | $N_1$ alone, quark | $N_1$ alone, gluon | $N_0+N_1$, quark | $N_0+N_1$, gluon |
|---|---|---|---|---|
| 2 | 17% | 9% | 0% | 0% |
| 4 | 15% | 8% | 0% | 0% |
| 6 | 12% | 6% | 0% | 0% |

The shower then reproduces $N_0+N_1$ completely, including the suppression that a medium-only shower has to discard.

For gluons this needs both spectra to end at $x = 1/2$. The two gluons of $g\to gg$ are identical, and we follow the harder one as the
emitter, with its clock. The tables of section 4.4 are from before $N_1$ was limited in this way. The reasoning is in `tauf_vacuum_shower.md`, section 3. In the 4 fm brick, the truncation takes away 2% of the
gluons in $N_1$ and 15% of their energy.

These numbers are expectation values for a fixed emitter, with $N_0$ in the cells from the start.

### 4.6 Where we differ from textbook GLV

**Sub-eikonal terms (T2 - T4).** In a medium at rest, the spectrum of arXiv:2406.14628 contains two terms beyond GLV, T3 and T4, which
oscillate as $\sin(k^2z/2xE)$. They carry an explicit factor $1/(xE)$, but integrating over $z$ gives a factor $2xE/k^2$ that cancels
it. Their contribution is therefore not suppressed by energy. It grows only slowly with path length (0.33, 0.60, 0.79 and 0.97 gluons at
1, 2, 4 and 8 fm, for 100 GeV), while GLV grows much faster:

| Share of T2 - T4 in $N_1$ | $L$ = 1 fm | 2 fm | 4 fm | 8 fm |
|---|---|---|---|---|
| $E$ = 100 GeV | 78% | 47% | 21% | 8% |
| $E$ = 20 GeV | 84% | 49% | 21% | 8% |

The relative size falls roughly as $1/(\mu L)$. That is the order of the corrections GLV drops by assuming that scattering happens
many screening lengths from the production point. We keep the terms, since they are part of the published result, but **in short or
dilute media the model is not textbook GLV**. Part of the good agreement in section 4.4 is also due to them: they fill in about half
of GLV's negative region.

**Other differences**

| | Textbook GLV | This model |
|---|---|---|
| Limits on $k_\perp$, $x$, $q$ | Set by the parton's energy $E$ | The same kind of limits, set by the energy in the fluid's rest frame. This makes them independent of rapidity |
| Scattering centres | One species | Thermal quarks and gluons, each with its colour factor |
| Medium | Static or simple expansion | Local temperature and flow from hydrodynamics |
| Vacuum term | Soft, fixed coupling | Soft, running coupling |
| Several emissions | Independent (Poisson) | Independent, but with recoil, and every gluon radiates in turn |

## 5. Benefits

- **A verifiable target.** Under GLV's assumptions, the algorithm reproduces a known analytic result, and the deviations are computed,
  not guessed.
- **Interference is kept.** No gluon is created before the phase that decides its probability has developed. Medium suppression removes
  real vacuum radiation.
- **One space-time picture.** Every parton has a birth point. Vacuum gluons formed in the medium scatter and radiate there, and gluons
  formed outside do not.
- **Little freedom to tune.** The medium coupling is the main parameter. The other scales are derived or are labelled model choices,
  varied to estimate uncertainty. The most important one is the lower limit of $k_\perp$ in vacuum radiation.
- **Radiation and elastic scattering see the same medium**, with one set of centres and cross sections and one momentum cutoff.
- **Flow is included** in the radiation and in the elastic kicks.

## 6. Limitations

### Inherited from N = 1 GLV

- **Single scattering per gluon.** A 4 fm brick at $T = 0.3$ GeV has $L/\lambda_g = 4.8$, so first order in opacity is a truncation and
  not a small-parameter expansion. Interference between several scatterings (the BDMPS-Z regime) is missing.
- **Large radiated fractions.** $N_1$ in that brick carries 35% of a 100 GeV gluon's energy, and at 8 fm more than all of it. The
  shower enforces the energy budget through recoil and rejected emissions, which goes beyond the calculation.
- **Soft gluon approximation.** $N_1$ is used up to large $x$, where it is not justified. At $L = 4$ fm, $x > 1/2$ carries 14% of the
  energy in $N_1$ at 100 GeV and 25% at 20 GeV. For gluons this part is cut off (section 4.5).
- **Static centres.** There is no recoil of the medium, no medium response, and no absorption of thermal gluons.
- **Massless partons.** There is no dead cone, so hard scatterings with heavy quarks are left out.

### From turning it into a shower

- **Independent emission** is a choice. N = 1 does not say how one emission affects the interference of the next.
- **Every daughter radiates as a complete emitter from its birth.** That its own branching took time is not taken into account. Wide-angle radiation, and with it the rate of jets in pp, then depends
  on the lower limit of $k_\perp$.
- **No colour coherence between emitters.** Two partons close together radiate independently, in vacuum and in the medium. Angular ordering of vacuum radiation exists as an option but is off, because it is not part
  of a single-emitter calculation. How much of it survives in a medium is an open question.
- **Double counting.** The part of $N_1$ that moves vacuum gluons in $k_\perp$ overlaps with the first elastic kick of those
  gluons. In a 4 fm brick this was about 19% of $N_1$ when last measured, with an earlier choice of where gluons appear. It changes the shape in $k_\perp$, not the number of gluons.
  It is not corrected: the consistency of the shower comes first.
- **Where gluons appear** is a matching prescription ($c_1 = 0.6$, varied between 0.4 and 1), not a prediction of GLV.
- **The jets of a dijet do not balance exactly,** because the hard process takes up the recoil of vacuum radiation locally, in each jet. The asymmetry $A_J$ is about a third larger than if both jets were
  corrected together at the end.
- **The scales of the coupling** are choices at this order.

### From the implementation

- **Energy range.** The productions so far limit the hard scattering to $\hat p_T < 360$ GeV, so jets near and above that are
  incomplete. This is a choice in the configuration. $N_1$ itself has no upper limit in energy since it is integrated directly.
- **Remaining frame dependence.** With transverse flow, one part of T4, proportional to $(\mathbf k\cdot\mathbf u)^2$, does not transform
  as it should. $N_1$ then varies with rapidity by up to 15%, against about 4% for T1 alone. The derivation has to be checked.

## 7. Status

| Part | State |
|---|---|
| Radiation algorithm against N = 1 | Validated in a brick at rest, also with $N_0$, recoil and elastic scattering switched on one by one (`brick_suite.md`) |
| Elastic scattering | Implemented; moments and limits tested |
| Evaluation of $N_1$ | Direct integration, within 0.1% of independent 2D integration in the brick |
| pp | Compared with data at 5.02 TeV. The result depends strongly on the lower limit of $k_\perp$, and no value describes the fragmentation function (`pp_comparison.md`). It is what a minimal cascade predicts; nothing is tuned to it |
| Coupling | Preliminary fit to $R_{AA}$ of charged hadrons in 30 - 50% PbPb: $\alpha_{\max}$ = 0.40 ± 0.09. Jets prefer 0.32 ± 0.03, compatible within errors (`running_coupling.md`) |
| Realistic medium | No large production with the current code yet |
| Pythia's shower before the medium | Tested at parton level in pp with an earlier version. Not usable at the moment |

Everything that is open or planned is listed in `open_points.md`. The main items for the physics: the lower limit of $k_\perp$, the $(\mathbf k\cdot\mathbf u)^2$ term, whether vacuum radiation follows a
turning emitter in QCD, and the uncertainties from $c_1$ and the scales of the coupling.

## 8. Reproducing the checks and reading further

From the root of the repository:

```bash
# Brick comparison with N = 1 (about 3.5 min; add --plot FILE.png for a figure)
python tests/validate_tauf_glv_brick.py --nsub 32 --events 300

# The whole shower in a brick, effects switched on one by one
python tests/brick_suite.py list
```

The tables over path length and the comparison with $N_0$ apply the same release schedule to the exact spectrum, with the functions of
the brick script. The normalization check in section 4.1 also used the exact kernel. Its counterpart in the test suite,
`TestNormalization`, uses `radiation.py` and agrees within 0.5%.

| Topic | Where (`claude_docs/`) |
|---|---|
| Design decisions | `tauf_hybrid_summary.md` |
| Open points | `open_points.md` |
| Radiation and elastic scattering in detail | `HANDOFF_tauf_hybrid.md` |
| Vacuum radiation and the boundary with Pythia | `tauf_vacuum_shower.md` |
| Coupling, recoil, position and direction of the gluons | `running_coupling.md`, `recoil_schemes.md`, `emission_position.md`, `turning_emitter.md` |
| Frames, kinematic limits, sub-eikonal terms | `subeikonal_terms_and_frames.md` |
| The algorithm | `ShellAccumulator` in `plasma_interaction.py` |

**References**

- Gyulassy, Levai, Vitev: nucl-th/0006010 (opacity expansion), nucl-th/0112071 (kinematic limits, several gluons)
- Radiation in a flowing medium: arXiv:2406.14628
- Elastic scattering in a flowing medium: Sadofyev, Sievert, Vitev, arXiv:2104.09513
