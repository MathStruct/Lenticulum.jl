#implementation

> `Provenance` declares what the message of a factor means, and `check_composition` compares the
> declarations of the factors that meet in a graph, before it is run. The report is a vector of `PropertyCheck`s in which
> a missing declaration is `:unknown`. Feature I56.

> Sources: code: `lib/Mycelium.jl/src/provenance.jl`; tests: `lib/Mycelium.jl/test/provenance.jl`. The rules and what they rest on: [[Evidence Provenance in Composition]]; the report's statuses: [[checks]].
>
> Theory (CT-ML wiki): [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion)

## How

A declaration is found by `declared_provenance(factor, channel)`, whose default is `nothing`, or in the keyword `declarations`, which
takes precedence. `check_composition(g)` goes once through the edges and collects the declarations per variable, for the
edges that send the variable a message, and per factor, for the evidence. Each variable with two messages or a target gets
seven checks, each connected part of the graph three. `property_status` combines the checks of one property over all
variables, the worst first; `property_checks(report, :y)` gives those of one variable.

**Priors are functions.** `_proportional` decides whether a product of priors is proportional to another one or, for
"counted twice without harm", to a constant on its support. Everything else follows from it:

| question | call |
|---|---|
| are two priors the same? | is $a$ proportional to $b$ |
| does counting $a$ twice change anything? | is $a$ constant on its support |
| does the product have the target prior? | is $\prod_i a_i$ proportional to $\pi$ |

- *Tables:* the range of $\sum_i\log a_i-\log\pi$ over the states with mass is at most `tol`, and the supports are equal.
- *Gaussians:* with $\Delta\Lambda=\sum_i\Lambda_i-\Lambda_\pi$, and $\Delta\eta$ likewise, let $d_j^2$ be the sum of the $|\Lambda_{jj}|$ of all the terms and $s_j$ that of the $|\eta_j|$. The test is
  $|\Delta\Lambda_{jk}|\le\texttt{tol}\,d_jd_k$ and $|\Delta\eta_j|\le\texttt{tol}\,(s_j+d_j)$. Both sides scale alike, so the units of the coordinates do not matter. A tolerance relative to $\lVert\Lambda\rVert$ would hide a difference in a direction of low precision.
- *Anything else:* `isequal`, and otherwise "cannot be compared", which becomes `:unknown`.

Values are compared on the host and without derivatives.

## Difficulties

1. **Without a target the wanted prior is not always defined.** If the carried priors agree, it is the common one. If they differ, no joint law has both models as marginals (`:priors_agree` is `:violated`), and `:prior_counted_once` is `:unknown`.
2. **An unknown message can or cannot repair a violation.** Two copies of a prior that is not constant are a violation whatever a third, undeclared message holds, as long as there is no target: a third prior that differs leaves no joint law. With a target the third could hold $1/a$, so the check says `:unknown`.
3. **A prior in unknown coordinates.** Equal arrays prove nothing then, so `:verified` becomes `:unknown`. A violation stays: if the coordinates agree the priors are wrong, and if they do not the product is.
4. **One factor can close a cycle with itself.** Two of its channels on one variable send it two messages, which are multiplied. The first version looked at connected parts with two factors or more and called this case `:inapplicable`. Now every part is checked for a cycle, and an observation that both messages declare is `:violated`.
5. **The Gaussian bound can overflow**, and an infinite bound accepts any difference. If it is not finite the priors count as not comparable.
6. **A likelihood has no reference measure, but the prior it was divided by has one.** So `:reference_measure` leaves likelihoods out, and `:prior_support` and `:stable_conditionals` require the measure of every prior they read.

## Tests

The oracle draws a joint law, computes each message from it as declared, runs `infer!` on the graph of these messages, and compares the marginal with the conditional of the joint. Over 600 random tables and 400 random Gaussian models,
with posteriors and likelihoods mixed, repeated observations, permuted or rotated coordinates and a second reference measure, the check reports a violation exactly when the two differ, if everything is declared and a target is given. With one
random field left out it is not verified, and never reports a violation where the answer is right. One case is exempt: a single message without declared evidence does pass, since there is nothing it could repeat.
These graphs are stars. A further 400 random graphs of one to three pair tables, with cycles and with factors that reach one variable through two channels, compare the marginals of a flooding schedule with enumeration: where they differ the report is never verified. Separate tests cover differing and missing priors, supports, dependence given $y$ (never `:verified`, though the other properties are), and graphs
of joint tables with and without the division by the shared prior.

## What it does not do

- It trusts the names. It reads no message, so it does not notice a false declaration, and not that a repeated observation was harmless (tested with one that determines $y$).
- It does not look at `VariableNode.space`, and does not compare a declared prior with the message.
- Two factors that share two variables form a cycle, `:acyclic_interfaces` is `:unknown`, and the joint law of the shared variables is not compared.
- Evidence is compared between all factors of a connected part, also when a clamped variable separates them.
- A device prior goes through `_host_values`; that path has no test.
