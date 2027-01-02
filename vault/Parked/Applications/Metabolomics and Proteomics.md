#application

> Where the exact relation is **stoichiometry**, the system is famously underdetermined, and a
> posterior therefore says something a point estimate structurally cannot.

> Sources: original to this vault (design and analysis; no single paper).
> tests: `tools/check_parked.py` (selected mathematical examples only)

## The relations

At metabolic steady state, the stoichiometric matrix $S$ and the flux vector $v$ satisfy

$$
S\,v \;=\; 0
$$

One row per balanced internal metabolite gives a linear factor. Exact local Gaussian updates do not imply exact loopy marginals.

Around it sit relations of decreasing certainty: enzyme kinetics (Michaelis–Menten, partly
known), thermodynamic constraints on directionality (known in form, uncertain in parameters),
and regulation (largely unknown).

## Underdetermination is the whole problem, and it is an argument for posteriors

The equality alone gives $\ker S$, of dimension $n-\operatorname{rank} S$ for $n$ fluxes. Linear inequalities give a polyhedron. Finite box bounds on every coordinate make it bounded, hence a polytope when feasible. For $S=(1,-1)$ with box bounds $0\le v_1,v_2\le 1$, the line $(t,t)$ becomes a segment with $0\le t\le 1$.

Flux balance analysis optimises a linear functional. A constant objective on the segment leaves all points optimal. A Bayesian analysis additionally needs a prior and observation likelihood that produce a proper posterior. Truncation by bounds generally leaves the Gaussian family. Report sensitivity to the prior along unobserved directions.

## What is observed

Metabolite concentrations (LC-MS, sparse and semi-quantitative), $^{13}\mathrm{C}$ isotope
labelling patterns, protein abundances (proteomics, different instrument, different noise
model, different coverage), and exchange fluxes at the boundary. Different modalities, wildly
different reliabilities, and coverage in the low tens of percent.

**Missing data is the normal case**, which is what `Observed` / `Unobserved` / `Latent`
encodes natively rather than by imputation.

## What would be learned

- **Kinetics** where the mechanism is unknown — a fitted flux–concentration relation.
- **Regulatory couplings**, which is mostly what is not in the stoichiometry.
- **Instrument response models** relating true abundance to measured intensity — genuinely
  learnable and genuinely uncertain.

Exact stoichiometry beside fitted kinetics is the grey-box case, and here it is not optional:
nobody has a mechanistic kinetic model of a whole metabolic network, and nobody would accept a
purely learned model that violated mass balance.

## What a residual means

A hard balance is zero at every feasible point. Inspect observation innovations, infeasibility or explicitly introduced balance slacks. Several combinations of missing reactions, annotation errors and sensor bias can explain the same discrepancies.

## One model, several questions

- Fluxes from concentrations and labelling.
- Concentrations predicted from a hypothesised flux state.
- **Which measurement would most reduce the uncertainty?** — an experimental-design question
  answered by asking what each candidate observation does to the posterior.

That last one is where uncertainty pays for itself in a field where each measurement is
expensive.

## What would be hard

- **Scale.** Genome-scale reconstructions have $10^3$–$10^4$ reactions. Feasible in
  principle for a sparse linear system, not for the current implementation
  ([[Parallelism and Compilation]]).
- **The polytope is not Gaussian.** Fluxes have sign constraints and bounds, so the posterior is
  a truncated distribution on a polytope. Gaussian beliefs are the wrong shape, and sampling on
  a polytope is its own literature.
- **Cycles.** Metabolic networks are dense with cycles — the TCA cycle is the textbook example —
  so the graph is loopy from the start ([[Loopy Message Passing]]).
- **Steady state is an assumption**, and the interesting biology is often the transient. That is
  the [[Time as a Base]] extension, with all its caveats.

Related: [[Motivating Examples]], [[Channels and Polarity]], [[Loopy Message Passing]],
[[Time as a Base]], [[Parallelism and Compilation]]
