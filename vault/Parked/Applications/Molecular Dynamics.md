#application

> The domain where the **energy-based reading is not an analogy** — a force field already *is*
> a sum of local energy terms over a graph, which is [[Energy-Based Factor Graphs]] §1 written
> in chemistry.
>
> It is also the domain where the honest fit is narrower than it first looks, and §"What would
> be hard" says why.

> Sources: original to this vault (design and analysis; no single paper).
> tests: no domain benchmark run. Treat this application as a proposed experiment.

## A force field is an energy-based factor graph

A molecular potential decomposes into local terms:

$$
E(\mathbf{x}) \;=\; \underbrace{\sum_{\text{bonds}} E_b}_{\text{2-body}}
\;+\; \underbrace{\sum_{\text{angles}} E_\theta}_{\text{3-body}}
\;+\; \underbrace{\sum_{\text{dihedrals}} E_\phi}_{\text{4-body}}
\;+\; \sum_{\text{pairs}} \bigl(E_{\text{LJ}} + E_{\text{elec}}\bigr)
$$

Bonded terms are local. Long-range electrostatics can couple many atoms, so a sum of energies need not give a sparse computational graph.

Some relations are **exact constraints** rather than soft energies: fixed bond lengths under
SHAKE/RATTLE are holonomic constraints, which are acausal relations in the strict sense — a
bond does not say which of its two atoms is the output.

## The honest use case: structure from sparse data

Integrating trajectories, sampling a canonical ensemble and conditioning on restraints are separate tasks. Unthermostatted Hamiltonian dynamics conserves energy and does not by itself establish canonical sampling.

The fit is **integrative structural biology**: determining a structure from sparse,
heterogeneous experimental restraints combined with a physical prior.

| source | contributes |
|---|---|
| NMR NOEs | noisy distance restraints between specific atom pairs |
| cryo-EM density | a spatial likelihood, not per-atom |
| SAXS / SANS | low-resolution shape information, heavily averaged |
| crosslinking–MS | sparse, ambiguous, sometimes wrong distance bounds |
| a force field | the physical prior over everything unconstrained |

Each observation needs a likelihood and an averaging model. An ensemble-averaged observable may constrain a distribution over conformations even when no individual structure achieves its value. Fix the rigid-motion gauge or compare structures modulo that symmetry.

## What would be learned

**Machine-learned interatomic potentials** — ANI, NequIP, MACE and their successors — replace
some or all of the classical terms with a fitted model trained on quantum-chemical reference
data. That is the grey-box case: learned energies beside exact holonomic constraints, in one
graph, with the experimental restraints beside both.

Also learnable: coarse-grained potentials, and instrument-specific noise models for each
experimental modality (which are usually guessed).

## What a residual means

**Strain**, and — more usefully — *incompatibility between the experiment and the force field*.
A restraint that a single structure cannot satisfy may reflect a bad measurement, a wrong
potential, or genuine conformational heterogeneity (ensemble averaging across multiple states);
per-factor attribution helps separate an isolated misassigned NOE from a systematically
mismodelled region or multi-state ensemble.

That is a real workflow question in structural biology and it is currently answered by
inspection.

## What would be hard

Several fundamental obstacles stand in the way:

- **Message passing is the wrong algorithm for sampling.** MD's task is to sample a
  high-dimensional, strongly-coupled Boltzmann distribution, and that is MCMC and integrator
  territory. Belief propagation on a dense nonbonded interaction graph has nothing to recommend
  it. The fit is *refinement against sparse data*, not simulation — and conflating the two would
  be overreach.
- **Nonbonded terms make the graph dense.** Bonded terms are sparse and local; Lennard-Jones is
  cut off while $1/r$ electrostatics is long-range (treated via Ewald/PME rather than a naive
  cutoff) and couples the system densely. Sparsity is what makes factor-graph
  inference cheap, and this domain does not have it where it matters.
- **Multimodality.** Conformational states are distinct modes, and Gaussian beliefs cannot
  represent them. `Mycelium` now supports `MixtureBelief` pooling ([[messages]] §1), but pooling
  two particle clouds (`SampleBelief`s) remains unsupported and high-dimensional mixture/ESS
  collapse is severe in a domain where multimodality *is* the science.
- **Scale and timescale.** $10^5$–$10^6$ atoms, and the interesting transitions are rare
  events many orders of magnitude beyond the integration step.

The defensible claim is therefore narrow and worth stating as such: **not molecular dynamics,
but Bayesian structure refinement on a molecular energy graph** — where the sparsity is in the
experimental restraints, the prior is a force field, and the product is a posterior with
per-restraint attribution.

Related: [[Motivating Examples]], [[Geometric Deep Learning and Physical Laws]], [[Energy-Based Factor Graphs]], [[Energy-Based Learning]],
[[messages]], [[Loopy Message Passing]]
