#application

> The domain where **the residual is the product**. Everywhere else a nonzero energy is a
> diagnostic; here it is a candidate trade signal once transaction costs and uncertainty are accounted for.

> Sources: original to this vault (design and analysis; no single paper).
> tests: no domain benchmark run. Treat this application as a proposed experiment.

## The relations

Assume synchronous frictionless prices; put–call parity, index–constituents and cash-and-carry are written in one numeraire, while triangular FX and cross-listing relate prices across currencies. Put–call parity below assumes European options on a non-dividend-paying underlying with deterministic risk-free rate $r$; cash-and-carry includes continuous dividend/convenience yield $q$ (with forward price $F$). Index weights absorb any divisor, and the listing example assumes a one-to-one conversion ratio.

| relation | form |
|---|---|
| put–call parity | $C - P = S - K e^{-rT}$ |
| triangular FX | $e_{A\to B}\, e_{B\to C}\, e_{C\to A} = 1$ (log-linear) |
| index vs constituents | $I = \sum_i w_i S_i$ |
| cash-and-carry | $F = S e^{(r-q)T}$ |
| cross-listing / ADR | $P_{\text{local}} = P_{\text{foreign}} \times \mathrm{FX}$ |

Individually, several are **linear** — or linear in logs — which puts them in the fragment where
`LinearConstraintFactor` is exact (combining level-linear and log-linear constraints on the
*same* underlying price requires a nonlinear $\exp/\log$ link). None designates an output: parity does not say which of the
four legs is "the answer", and in practice you infer whichever one you cannot observe cleanly.

## What is observed

Quotes from multiple venues, at different times, with bid–ask spreads, varying liquidity and
missing instruments. **Asynchrony is not a nuisance here, it is the microstructure** — two
venues quoting the same relation at slightly different timestamps is where a large part of the
signal lives.

That is a strong case for [[Time as a Base]]: a price is a trajectory queried at a time, not a
value attached to a tick.

## What would be learned

- A **volatility surface** — fitted, not derived, and feeding the option legs.
- An **illiquid or exotic instrument's** pricing model, where no closed form applies.
- A **microstructure noise model** — how much of an observed deviation is spread versus signal.

Mixed with exact parity relations in one graph, which is the grey-box case: the relations you
trust constrain the components you fitted.

## What a residual means

A discrepancy can reflect stale quotes, costs, uncertain inputs or misspecification. Compare against bid and ask feasibility and a fitted uncertainty model before interpreting an apparent parity violation. A small posterior variance alone establishes no executable opportunity.

## One model, several questions

- **Which leg is stale?** Clamp the liquid legs, infer the illiquid one, compare with its quote.
- **What is the implied state?** Clamp all quotes, read the latent (implied vol, implied
  dividend, implied borrow).
- **What if this leg moved?** Clamp a hypothetical and propagate.

Same relations, different clamps.

## What would be hard

- Heavy tails call for a suitable observation likelihood. Compare a robust likelihood against the Gaussian baseline using held-out coverage and simulated outliers.
- **The relations hold only approximately.** Transaction costs, borrow costs, settlement and
  short constraints all widen parity into a no-arbitrage inequality band (zero penalty inside
  the bid–ask/cost bounds, arbitrage outside). Approximating a flat band by a Gaussian soft
  constraint penalises deviations quadratically even inside the band, and shows that the
  "exact relation" framing is already an idealisation.
- **Regime change.** The learned components are non-stationary, and nothing in the framework
  tracks that a fitted factor has gone stale.
- **Latency.** If the residual is the signal, the inference has to run at market speed. See
  [[Parallelism and Compilation]]: after the I5 fix a sweep scales linearly in the number of
  factors, but per-message allocations, GC pauses and the lack of compiled execution plans
  still keep latency well above market-microstructure budgets.

Related: [[Motivating Examples]], [[Scalar and Multivariate Energy]], [[Time as a Base]],
[[messages]], [[Parallelism and Compilation]]
