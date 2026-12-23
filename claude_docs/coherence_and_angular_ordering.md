# Colour coherence and angular ordering

Interference between the partons of a shower: what QCD says about it, what the option `jet.tauf.N0_ANGULAR_ORDERING` (**off by default**) does for
N_0, a known problem of that option with its intended fix, and what is neglected in N_1 (2026-12-23). The shower itself is described in
`tauf_vacuum_shower.md`.

**Decision (user, 2026-12-23): stay with single-emitter GLV as far as possible.** Interference between emitters is an additional physics ingredient that
GLV does not predict. An antenna calculation may be considered in the future (section 5).

In short:

- Angular ordering is interference between *several* emitters in vacuum QCD. A single GLV emitter neither contains nor contradicts it.
- The option limits the vacuum radiation N_0 of a parton to the angle of the branching that made it. N_1 is never limited.
- A medium can destroy the coherence, and the switch does not know about that.
- **Known problem:** hard-process partons that radiated in Pythia mostly get the wrong angle (section 4). Not fixed yet.
- N_1 of several partons is added up without their interference. For narrow pairs this is expected to give too much radiation (section 5). Not measured.

## 1. Motivation: coherence in vacuum

**The effect.** A gluon with transverse wavelength 1 / k_perp cannot resolve two partons that are closer together than that when it forms. It is
then radiated by their total charge. For a soft gluon this becomes a condition on angles: below the opening angle of the pair it sees the
individual charges, above it only their sum [6]. The QED analogue is the Chudakov effect: a narrow e+ e- pair hardly ionizes until it has separated,
because its total charge is zero [4].

**The formula.** For a soft gluon off a quark-antiquark pair in a colour singlet, with n = p / E [5]:

    dN / d^3k  ~  alpha_s C_F / omega^3  *  (n_q . n_qbar) / ((n_q . n) (n_qbar . n))

The two collinear poles can be separated into one term per parton. Averaged over the azimuth around its own parton, the quark's term is

    dN_q  =  (alpha_s C_F / pi)  (d omega / omega)  sin(theta) d theta / (1 - cos(theta))  *  Theta(theta < theta_qqbar)

So the interference turns into a sharp limit, but only after the azimuthal average. If the pair has a net charge (from a gluon, say), there is also
radiation at theta > theta_pair, with the colour factor of the parent [7].

**In a shower.** The same argument applies to every branching. Soft wide-angle radiation can be treated *as if* it had been emitted before the more
collinear branching, by the parent. A shower of independent collinear emissions gets this right if it is ordered in the opening angle [4]. The
original papers are [1-3].

**What goes wrong without it.** After q -> q g, a soft gluon at a wide angle is radiated by both daughters, with C_F + C_A instead of C_F.

**What the derivation assumes:** a gluon much softer than both partons, small angles, and an average over the azimuth.

## 2. Motivation: coherence in a medium

The standard spectra of medium-induced radiation (GLV, BDMPS-Z) are for one emitter. They say nothing about interference between the partons of a
shower or about an ordering variable, so Poisson emission is a working hypothesis [5, 8]. The papers below study a pair of emitters, an "antenna".

**One scattering, the order of our N_1** [5, 8]. The induced spectrum of the pair is the sum of the two GLV spectra *plus interference*.

- For soft gluons the interference cancels the GLV spectra *inside* the pair. What is left is vacuum-like radiation *outside*: "antiangular ordering".
- What counts is the size of the pair, r_perp ~ theta L, against 1 / m_D.
  - r_perp < 1 / m_D ("dipole" regime): radiation mainly at angles wider than the pair, in proportion to a decoherence parameter ~ r_perp^2.
  - r_perp > 1 / m_D ("saturation" regime): gluons with omega > m_D / theta are emitted independently by each parton, inside the pair. Only
    there does the sum of two GLV spectra hold.
- For soft gluons and r_perp > 1 / m_D the decoherence parameter is ~ L / lambda [8]. Above one mean free path it exceeds 1, and higher orders in
  opacity are needed.

**Many scatterings** [7]. For soft gluons off the quark of a singlet pair, the vacuum formula above changes to

    Theta(theta < theta_qqbar)  ->  Theta(theta < theta_qqbar) + Delta_med Theta(theta > theta_qqbar)

Delta_med = 0 is the coherent vacuum result. Delta_med = 1, an opaque medium, removes the angular limit: both partons radiate as if alone in vacuum.
(Eq. (15) of [7] is printed with a minus sign in front of Delta_med. Only a plus gives its opaque limit, eq. (16).)
In a static medium [6]:

    Delta_med  ~  1 - exp(-(theta / theta_c)^2),     theta_c = sqrt(12 / (qhat L^3))

Pairs narrower than theta_c stay coherent and lose energy like one parton. Ref. [9] defines theta_c with 2 instead of sqrt(12), so it is known only up
to such a factor. For *illustration*, qhat = 1 GeV^2/fm and L = 4 fm give theta_c = 0.05 - 0.09.

**Vacuum-like emissions in a medium** [9] (dense medium, multiple soft scattering, double-logarithmic accuracy):

1. *Emissions that form inside the medium* (k_perp^2 >> qhat tau_f) stay ordered in angle, even for pairs wider than theta_c. An emission wider than
   its pair forms before the pair has lost its coherence.
2. *The first emission that forms outside the medium* may have any angle, if its source was made inside with theta >> theta_c.
3. *Later emissions outside* are ordered again.

## 3. What is implemented

One more upper limit on the k_perp of N_0 (`plasma_interaction.ShellAccumulator.vacuum_kt2_max`), with x = omega / E:

    k_perp  <=  x (1 - x) E theta_max

At small angles, k_perp / (x (1 - x) E) is the opening angle of the new branching. The limit is used when the shells are filled, when an emission is
sampled, and at release with the energy left by recoil. `Particle.xi_max` = 1 - cos(theta_max) carries it, with 2 for "no limit".

| Parton | theta_max |
|---|---|
| New daughter in the shells: gluon from N_0 or N_1, both quarks of g -> q qbar | opening angle of its branching, after recoil |
| Continuing emitter | unchanged by its own emissions |
| Parton emitted in Pythia's shower | opening angle of that branching (`ApeUserHooks.shower_start`) |
| Parton from the hard process, ISR or MPI | angle to its colour partner, for a gluon the wider of two (`pythia.color_partner_angle`). **See section 4** |

**Why the continuing emitter keeps its limit.** It stands in for the parent, whose charge it has, and makes the wide-angle radiation that the daughter
may not make. The shells are ordered in formation time, so a later gluon can correctly be wider than an earlier one.

**Where it applies:** N_0 of all channels, in the medium and in the pp reference. It needs `jet.tauf.VACUUM`.

**Where it does not apply:**

- *N_1.* But the daughter of an N_1 emission gets a limit on its own N_0.
- *Successive emissions of one parton.*
- *Emissions that Pythia keeps.* Its dipole shower treats coherence in its own way, with the switch on or off.
- *The birth factor* (`tauf_vacuum_shower.md` section 4), which is separate and always on. At small angles, for a daughter with energy fraction z, it is 1/4 at
  theta = theta_max sqrt((1 - z) / (x (1 - x))). Soft gluons can therefore be much wider than theta_max without angular ordering.

**Diagnostics:** `rad_n0_removed_ao` (N_0 removed at the fill). `rad_neg_source` counts negative N_1 that is clipped only because N_0 was reduced, by this or by the parton's origin.

**Tests:** the fill against independent quadrature with the switch on, and the angles that are handed on (`tests/test_vacuum_shells.py`). In pp there
are the arms `shells_*_ao` of `tests/validate_fsr_veto_pp.py`. We know of no test or run in a medium.

### How well it fits this model

- **In vacuum the physics is sound, the cut is rough.** It is applied at every x and to g -> q qbar, beyond the soft gluons of the derivation.
- **In a medium it is one of two limits.** The switch means Delta_med = 0 for every parton at all times. Off means independent emitters at all times,
  which overestimates wide-angle radiation in vacuum too. By [9], most in-medium vacuum-like emissions should be ordered, and the first one outside
  should not be. That result is for a dense medium. How far it holds for the few scatterings of GLV is open.
- **N_0 and N_1 are treated differently.** With the switch on, a daughter's N_0 is coherent with its sibling, but its N_1 is that of an independent
  emitter, although N_1 is interference with the same vacuum field. The switch does not address the
  interference that is missing in N_1 itself (section 5).

## 4. Known problem: the colour partner is looked up too late

**What happens.** A parton from the hard process has no branching that made it, so `ape_partons` uses the angle to its colour partner. It looks for the
partner among the *final* partons, after Pythia's shower. If the parton has radiated there, its partner is often its own gluon, or a descendant of it.
The limit is then about the angle of its own emission.

**Why this is wrong.** It breaks the rule of section 3 that the continuing emitter keeps its limit. The gluon is limited to the same angle, so nobody
makes the radiation wider than the pair. It is lost instead of being emitted once. It also depends on the seam: whether a parton gets the right limit
depends on whether Pythia or the shells made its first emission.

**How often.** 400 events, p_T-hat 60 - 100 GeV, tau_0 = 0.37 fm, ISR on, MPI off. Only partons that continue one of the two hard partons:

| Parton | Number | Median theta_max | N_0 kept | N_0 removed by the limit |
|---|---|---|---|---|
| quark, no emission kept by Pythia | 97 | 1.29 | 2.95 | 0.21 |
| quark, has emitted: partner is its own emission | 92 of 93 | 0.63 | 2.31 | 0.36 |
| gluon, no emission kept by Pythia | 141 | 1.57 | 6.97 | 0.13 |
| gluon, has emitted: both partners are its own emissions | 142 of 403 | 0.89 | 5.70 | 0.24 |
| gluon, has emitted: at least one other partner | 261 of 403 | 1.35 | 6.61 | 0.14 |

The rows also differ in parton energy, so the differences are not purely the effect of the wrong angle. For quarks the limit removes 13% of N_0 instead of
7%. The effect on jets has not been measured. The angular-ordering results in `tauf_vacuum_shower.md` section 6 were made with this problem.

With the switch off, nothing is affected: `xi_max` is stored but not used. With `SHOWER: False` there are no earlier emissions, and the problem is absent.

### Intended fix (not implemented)

Take the angle where the parton's shower *started*, as is already done for `kt_max`:

1. In `ApeUserHooks.shower_start`, for a parton of kind "hard", return the angle to the colour partner of its *origin entry* instead of `None`.
   `_origin_of` finds the entry that starts the lineage, but it stops at FSR daughters. For a continuing emitter the value has to come through
   `starts[continuing] = mother_start`, which already hands on `kt_max` in this way.
2. Look for the partner among the partons of the same scattering as they were then, not among the final ones. For a gluon take the wider of the two.
3. Remove the later lookup in `ape_partons`, or keep it only as a fallback.

*To decide:*

- **Partner in the initial state.** A colour line can connect an outgoing parton to an incoming one. The natural choice is the angle to the incoming
  parton's direction. Today the final record supplies a beam remnant or an ISR parton instead, or no limit if nothing matches.
- **Partons from ISR.** Their partner has to be taken at the branching that made them.

*Tests to add:* a hard parton that has emitted in Pythia hands over the same `xi_max` as before its emission; a daughter still gets the angle of its
branching; results with the switch off do not change. Then repeat the `shells_*_ao` arms and correct the table in `tauf_vacuum_shower.md`.

### Other limitations

- **After g -> q qbar the wide-angle radiation is lost,** because the gluon ends and nobody stands in for its charge C_A. Not solved by the fix above.
- The angle of a branching is fixed when it happens. Later elastic scatterings that open or close the pair do not change it.

## 5. N_1 of several emitters: the neglected interference

**This is not an error in N_1.** For one parton in a brick, N_1 is what GLV gives. The question arises only when the shower has several partons, and GLV has no
answer to it: the spectrum of a pair is an additional physics ingredient.

**What is neglected.** After a branching into b and c, the amplitude for an induced gluon is a sum over both emitters:

    |M_b + M_c|^2  =  |M_b|^2 + |M_c|^2 + 2 Re(M_b M_c*)

Our shells sample the first two terms, one GLV spectrum per parton. The third is left out. The interference that GLV does contain is between the
scattering centres and with the production of the *same* emitter.

**When it matters.** The medium cannot tell b from c while their separation r_perp ~ theta L is below the screening length 1 / m_D.

- *Narrow pair,* r_perp < 1 / m_D: the interference is as large as the GLV terms. For soft gluons off a colour singlet it cancels them inside the pair [5].
  Our pairs carry colour. For theta -> 0 they have to radiate like their parent, by conservation of colour, while we add the charges of the daughters:

| Branching | theta -> 0 | Independent N_1 | Ratio |
|---|---|---|---|
| q -> q g | C_F = 4/3 | C_F + C_A = 13/3 | 3.25 |
| g -> g g | C_A = 3 | 2 C_A = 6 | 2 |

- *Wide pair,* r_perp > 1 / m_D: gluons with omega > m_D / theta are emitted independently [8], as in our shower. Softer ones still interfere.

*Scale:* T = 0.3 GeV and g = 2.126 give m_D = 0.74 GeV and 1 / m_D = 0.27 fm. The border is at theta ~ 0.07 with 4 fm of medium left, and ~ 0.3 with 1 fm.

**Expected effect (inferred, not measured).** Too much induced radiation, and so too much energy loss, from collimated showers. The fitted coupling may
compensate part of it. The ratios in the table are upper limits: they hold for gluons much softer than both daughters, but a soft daughter has little energy to
radiate, and its clock starts late.

**Limits of the comparison.** Refs. [5, 8] have a pair made at one point at the start of the medium. Our daughters appear at different times inside it.

**Angular ordering is no remedy.** The switch limits N_0 only. The same cut on N_1 would be wrong, because the soft induced radiation of a narrow pair is
mainly *outside* its opening angle.

**Options for the future.** None is planned now:

1. *Measure the size first:* the share of N_1 that comes from daughters still within 1 / m_D of their sibling. This needs no change of the physics.
2. *Antenna at first order in opacity,* for N_0 and N_1 together [8]. The principled extension at the order of GLV, but a large change: emitters would no
   longer evolve independently. For soft gluons it needs L / lambda <~ 1 (section 2).
3. *Let a pair radiate N_1 as its parent* until its separation exceeds ~ 1 / m_D. Simple, but a model choice, not a derivation.

## 6. Use

- **Principled GLV (the present aim): off.** Partons then radiate independently, N_0 and N_1 alike. The missing interference is a stated limitation of the model.
- Comparisons with GLV: off.
- To estimate the uncertainty from coherence in N_0, it can be run on and off, after fixing section 4, with the same setting in the medium and the pp
  reference.
- That it brings the multiplicity close to Pythia's (from about 1.2 to 1.03 times) is no argument for it.
- *Idea, not worked out:* the limit could be lifted with the probability Delta_med, or only for the first emission that forms outside the medium, as in [9].

## References

Refs. [5-7] and [9] were consulted in the main text, [4] and [8] in the relevant sections. [1-3] are cited as the original sources; we have not read them.

1. A. H. Mueller, Phys. Lett. B 104 (1981) 161. B. I. Ermolaev, V. S. Fadin, JETP Lett. 33 (1981) 269.
2. A. Bassetto, M. Ciafaloni, G. Marchesini, Phys. Rept. 100 (1983) 201.
3. G. Marchesini, B. R. Webber, *Simulation of QCD jets including soft gluon interference*, Nucl. Phys. B 238 (1984) 1.
4. A. Buckley et al., *General-purpose event generators for LHC physics*, Phys. Rept. 504 (2011) 145, [arXiv:1101.2599](https://arxiv.org/abs/1101.2599), section 4.
5. Y. Mehtar-Tani, C. A. Salgado, K. Tywoniuk, *Antiangular ordering of gluon radiation in QCD media*, Phys. Rev. Lett. 106 (2011) 122002,
   [arXiv:1009.2965](https://arxiv.org/abs/1009.2965). First order in opacity.
6. J. Casalderrey-Solana, Y. Mehtar-Tani, C. A. Salgado, K. Tywoniuk, *New picture of jet quenching dictated by color coherence*,
   Phys. Lett. B 725 (2013) 357, [arXiv:1210.7765](https://arxiv.org/abs/1210.7765).
7. Y. Mehtar-Tani, C. A. Salgado, K. Tywoniuk, *Jets in QCD media: from color coherence to decoherence*, Phys. Lett. B 707 (2012) 156,
   [arXiv:1102.4317](https://arxiv.org/abs/1102.4317). Multiple scattering, soft gluons.
8. Y. Mehtar-Tani, C. A. Salgado, K. Tywoniuk, *The radiation pattern of a QCD antenna in a dilute medium*, JHEP 04 (2012) 064,
   [arXiv:1112.5031](https://arxiv.org/abs/1112.5031). First order in opacity, singlet and octet pairs.
9. P. Caucal, E. Iancu, A. H. Mueller, G. Soyez, *Vacuum-like jet fragmentation in a dense QCD medium*, Phys. Rev. Lett. 120 (2018) 232001,
   [arXiv:1801.09703](https://arxiv.org/abs/1801.09703).
