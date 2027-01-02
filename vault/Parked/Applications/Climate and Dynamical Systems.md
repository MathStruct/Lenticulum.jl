#application

> Data assimilation is factor-graph inference with different vocabulary, an enormous state, and
> a sixty-year head start. The interesting question is not whether the shape fits — it plainly
> does — but what a relational, grey-box treatment would add.

> Sources: original to this vault (design and analysis; no single paper).
> tests: no domain benchmark run. Treat this application as a proposed experiment.
>
> Theory (CT-ML wiki): [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy)

## The relations

| relation | says |
|---|---|
| the discretised dynamics | consecutive states are related by a PDE solve |
| balance laws | change equals sources minus sinks and net outward flux |
| observation operators | a satellite radiance is a functional of the state |
| boundary and forcing | the system is driven by things it does not determine |

Declare the domain, boundary fluxes, external forcing and discretisation. A closed invariant is a special case. A small positive noise variance allows violations. A hard constraint requires exact support or an enforcing parametrisation.

## The field already does this, under other names

Strong-constraint 4D-Var optimises a background and observation cost subject to the model trajectory. Weak-constraint formulations add model error. With corresponding probabilistic assumptions this is MAP estimation. A MAP point does not give a posterior covariance.

**The Ensemble Kalman Filter** propagates an ensemble and updates it against observations: a
sample-based belief with a Gaussian update rule, sidestepping the sample-cloud pooling problem
that [[messages]] §1 leaves open for two `SampleBelief`s (and the ESS collapse of importance
reweighting in high dimension).

So both dominant methods are instances of the framework, and the framework's contribution would
have to be at the margins the existing methods leave: a genuine posterior rather than a MAP
(4D-Var), non-Gaussian updates (EnKF), and learned components inside the model rather than
bolted beside it.

## What is observed

Satellites, radiosondes, buoys, ships, stations — different instruments, different error
characteristics, wildly non-uniform coverage in space and time, and **asynchronous by nature**.
The observation operator is often the hardest part of the model.

Asynchrony over a continuum is the [[Time as a Base]] case: state as a trajectory queried at
observation times rather than a value at grid times.

## What would be learned

This is where the domain has moved and where the fit is sharpest. **Subgrid parametrisations** —
clouds, convection, turbulence, radiation — are the known unknowns of climate modelling, they
are the dominant source of inter-model spread, and they are increasingly being replaced by
learned emulators.

A learned convection scheme inside a model that must still conserve mass and energy is exactly
the grey-box case, and one prominent failure mode of naive ML parametrisations is drift because
nothing forces conservation (though exact conservation alone does not prevent coupled dynamical
instability or blow-up).

> Learned components that must respect exact conservation laws is not a niche requirement here.
> It is the central open problem of ML-augmented climate modelling.

## What a residual means

Inspect innovations by time, region and sensor, allowing for correlated observation error. Compare held-out predictive scores. Interpreting approximate free energy as evidence requires consistent normalisation and control of the approximation error.

## One model, several questions

- **Assimilation**: observations clamped, state inferred.
- **Prediction**: state clamped, future propagated.
- **Attribution**: clamp a counterfactual forcing and ask what the state would have been.
- **Observing-system design**: which new instrument most reduces posterior uncertainty?

The third is the socially consequential one and it is a polarity choice.

## What would be hard

This domain is among the least tractable in the application notes, and that should be said plainly.

- **Scale.** $10^8$–$10^9$ state variables. Nothing in this project is within several orders
  of magnitude ([[Parallelism and Compilation]]), and operational assimilation is already at the
  limit of the largest machines available.
- **Chaos.** Sensitivity to initial conditions bounds predictability regardless of method, and
  linearised error propagation is valid only over short windows — which is why 4D-Var uses a
  window at all.
- **Strong nonlinearity**, so the exact linear-Gaussian results do not apply.
- **The dynamics factor is a PDE solve.** Wrapping one as a factor means each message costs a
  model run, which changes the economics of message passing entirely: you cannot iterate.

The realistic reading is that this domain is a **source of structure to learn from** rather than
a near-term target — 4D-Var and EnKF are worth studying as two well-tested answers to questions
this project has open, especially the EnKF's treatment of sample-based beliefs.

Related: [[Motivating Examples]], [[Energy-Based Factor Graphs]], [[Time as a Base]],
[[messages]], [[Parallelism and Compilation]], [[The Linear Gaussian Chain]]
