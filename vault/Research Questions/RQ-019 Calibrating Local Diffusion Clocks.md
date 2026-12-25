#open-problem

> **Status: open (2026-12-23).** Area: diffusion and inference. Related: [[Local Clocks for Diffusion Factors]].

> Sources: original to this vault. The linked note gives the derivations and references.

## Question

Which local messages recover a specified clean joint posterior when frozen factors use different noise schedules?

## Setting

A clean separator with two conditionally independent noisy observations. Declare whether each model sends a likelihood, a posterior or an energy.

## What is known

Integrated times determine VP corruption laws. Gaussian likelihood messages compose in information form. Equal times do not make smoothing commute with products.

**Scalar Gaussian messages** (2026-12-25, not reviewed). Factor $i$ has a likelihood of the clean separator with the precision $p_i>0$ and the mean $m_i$. Its noisy copy, rescaled by $1/\alpha$, adds the variance
$v_i=\sigma_i^2/\alpha_i^2$. The message then has the mean $m_i$ and the precision $s_i=p_i/(1+p_iv_i)$.

- **Enough:** the likelihood message and its own $v_i$. Then $p_i=s_i/(1-s_iv_i)$, and the clean messages add up to the clean product, for any times.
- **Multiplying the noisy messages** gives more precision than the noisy product, at equal times too. The mean moves towards the less certain message, unless the precisions or the means agree.
- **A wrong time $w$** gives $p/(1+p(v-w))$. For $p\,|v-w|<1$ the relative error is at most $p|v-w|/(1-p|v-w|)$. So the mismatch counts relative to the variance $1/p$ of the clean message, and a sharp message is
  the sensitive one. For $w\ge v+1/p$ the result is no precision at all.
- **Posteriors** with a common prior of precision $p_0$ from $k$ factors add $(k-1)p_0$ too much. The receiver can remove it only if it knows $p_0$ and that the messages contain it.

In Lean (`lean/Lenticulum/LocalClocks.lean`): `clean_smooth`, `clean_sum`; `smooth_add_lt`, `smoothed_mean_iff`; `clean_wrong_time`, `clean_error_le`; `posterior_count`. The laws behind $s_i$ are `port_law` and
`port_message` in `lean/Lenticulum/BlockClocks.lean`. Not in Lean: the direction in which the mean moves. A script (not in the repository) checked the inequalities and this direction on 100 000 random cases. Open: vectors,
messages that are not Gaussian, and learned denoisers.

## What would count as an answer

Characterise sufficient information at a port, including prior and evidence provenance. Bound posterior error under time mismatch and compare the augmented model with the intended clean product.

## Why it matters here

A shared numerical time can mean different noise levels. An apparently confident combined prediction may count the training prior twice.

## Leads

F24 is done for Gaussian experts ([[Relation and Clock Experiments]] §5): messages at different integrated times agree with dense conditioning. A port needs the integrated time, the training prior of the expert, and whether its noisy copy is its own; each mistake is measured there. Training priors of variance 0.5 and 2 with a fixed likelihood are part of it. F23 is done too (§6 there): with an exact denoiser the path of the block clocks changes only the covariance of the ancestral sampler, and for a correlated pair a predictor trained only at equal clocks failed where the clocks were far apart. [[Backlog Done 2026-12]] records F24.

[[Backlog F Families]] records the experiment design.
