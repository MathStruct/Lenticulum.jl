#application

> The domain where the physics and the economics are **both** networks of constraints, and
> where the standard method is already a factor graph under another name.

> Sources: original to this vault (design and analysis; no single paper).
> tests: no domain benchmark run. Treat this application as a proposed experiment.

## The relations

Two layers, both acausal, sharing variables:

**Physical.** Kirchhoff's current law at every bus ($\sum_k i_k = 0$), Kirchhoff's voltage law
around every loop, line-flow equations relating flows to voltage magnitudes and angles (angles
alone in the DC approximation), and the generation–load
balance. None has an input or an output — a bus does not "cause" its incident currents.

**Economic.** Market clearing, bid stacks, ramp limits, transmission constraints, and the
locational prices that come out of them. Also relations rather than assignments.

For a connected DC network with positive (inductive) line susceptances (or any nonsingular reduced Laplacian), grounding one bus removes the common angle shift. Check observability separately. Linear Gaussian measurements admit a direct reference solve. Line limits, dispatch inequalities and market clearing require additional modelling.

## The standard method is already this

Under additive Gaussian measurement errors, least squares weighted by the inverse covariance of the errors is a maximum likelihood state estimate. Add a Gaussian prior for a regularised MAP estimate. Nonlinear AC observation equations generally give a non-Gaussian posterior.

Which means the framework does not have to argue its way in — it has to justify what it adds:
a posterior instead of a point, learned components alongside the physics, and one model
answering more than one question.

## What is observed

SCADA measurements at some buses, PMUs at a few, meter readings at slow cadence, and nothing at
all at most distribution-level nodes. Partial observation is structural — grids are
*chronically* under-instrumented at the edges — and the observability analysis that grid
operators run is precisely the question of whether a polarity is well posed.

## What would be learned

- **Renewable generation forecasts** — wind and solar, the dominant source of uncertainty.
- **Demand models**, increasingly with behind-the-meter solar and storage that nobody measures.
- **Distribution-network topology and impedances**, which are frequently wrong in the records.

All beside exact Kirchhoff constraints. That is the grey-box case in its clearest industrial
form: physics you would never want to learn, next to quantities you can only learn.

## What a residual means

A large normalised residual can indicate a bad sensor, topology error or unmodelled injection. These causes need not be identifiable. In a three-bus test, simulate each separately and compare detection and false-alarm rates at fixed noise.

## One model, several questions

- **State estimation**: measurements clamped, state inferred.
- **Contingency analysis**: hypothesise a line outage, propagate, ask what the state would be.
- **Observability**: is this set of measurements enough to determine the state? Topological
  observability is a necessary graph condition, while algebraic/numerical observability also
  requires full column rank and adequate conditioning of the measurement Jacobian $H(x)$ (which
  depends on line parameters and, in AC, the operating point).
- **Optimal dispatch (OPF)**: goes beyond clamping channels by adding a cost objective and
  inequality constraints (thermal line limits, generator and voltage bounds — convex LP/QP in
  DC-OPF, nonconvex in AC-OPF), with locational prices arising as KKT dual multipliers.

For the equality/estimation queries, it is the same network with different clamps. [[Channels and Polarity]].

## What would be hard

- **AC power flow is nonlinear** — the exact results here are linear-Gaussian, so full AC is
  approximate. DC is linear and widely used, which is a real foothold, but it is an
  approximation before you start.
- Compare converged loopy means and variances with a grounded direct solve. Check failures and rank separately. Uninformative initial messages can stall on a pure constraint loop.

Related: [[Motivating Examples]], [[ModelingToolkit as an Acausal Relation]],
[[Channels and Polarity]], [[Loopy Message Passing]], [[Parallelism and Compilation]]
