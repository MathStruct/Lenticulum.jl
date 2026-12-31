#overview #comparison

> Does a good average joint fit hide a failed direction, and does training over queries repair it? One small learner, trained on the joint
> law and on sampled queries with the same number of gradients, and scored exactly on every query (backlog L37).

> Sources: original to this vault; code: `bench/query_training.jl`. The setting is that of [[Relation and Clock Experiments#^prop-conditional|the bound for rare evidence]] (F22) and [[RQ-018 Compatible Conditional Measures|RQ-018]], the fixtures are from [[Small Adversarial Cases for Relational Models]], the learner is from [[Exchanging Beliefs Between Frozen Models]] §6.

## 1. Plan

Written on 2026-12-31, before the first full run. Changes made later are listed at the end of this section.

**Worlds.** Five binary variables, so all 32 states can be listed: a source $S$, rare with mass $m$; a reading $R$ of it, right in 90 % of the cases; a fair first letter $A$; a reading $M$ of $A$, right in 90 %; a last letter $Z$.

- *copy*: the common source copies $A$ to $Z$, the rare one reverses it (the fixtures `copy` and `duplicate`). Some answers are impossible.
- *weights*: $Z$ has the branch weights $(0.9,0.1)$, swapped for the rare source (F22). Every answer is possible, only the weights can be wrong.

The rare mass is $m=1/2$ (a control), $1/8$, $1/64$ and $1/512$. The data are 4096 samples: about 64 from the rare source at $m=1/64$, 8 at $1/512$.

**Learner.** The latent class model of F18, a mixture of $K$ classes with independent variables in each. All its marginals and conditionals are closed forms. Four classes represent both worlds exactly, three do not, and eight have room to spare.

**Queries.** A query observes a set of variables (a mask) and asks for the joint law of the others: 30 masks. Ten are held out for each seed, in one of two ways. *Random*: two of the eight masks of the *rare direction* below and eight others. *Direction*: all eight of these and two others.

**Rare direction.** The masks for which the two sources give different answers: $S$ and exactly one of $A,Z$ observed in *copy*, $S$ but not $Z$ in *weights*. The main measure is the total variation (TV) between the exact answer and the model's, given that the source is the rare one, averaged over the evidence with its probability and over the eight masks.

**Arms.** All use Adam with the same start and the same data.

| arm | loss of one example | gradients of a log marginal |
|---|---|---|
| joint | $-\log q(x)$ | 1 |
| masks | $-\log q(x_{\text{rest}}\mid x_{\text{observed}})$, mask uniform over the 20 trained ones | 2 |
| rare | the same, with the evidence drawn uniformly from the values seen in the data, so with weight 1/frequency | 2 |
| worst | as masks, with weights on the masks that grow with their excess loss (group DRO, step 0.01) | 2 |

- **Equal compute.** Every step has 256 gradients of a log marginal, so the joint arm sees 256 examples a step and the others 128. The program counts them and stops if two arms differ. There are 4000 steps.
- **Rare branches are reweighted through the evidence**, not through the answer: a weight that depends on the answer would change the conditional law that is learned.
- **The worst polarity is the worst mask**, measured by the loss above the conditional entropy in the data. The plain loss would only find the mask with the most uncertain answer.

**Settings.** The rate 0.03, multiplied by 0.3 after each quarter, is that of `bench/symmetry_learner.jl`. A pilot on other seeds looked at the joint arm only: its joint error, and its rare direction for $m=1/2$. It covered the rates 0.01, 0.03 and 0.1 with 4000 and 16,000 steps, and gave no reason to change them. A smoke run with two seeds and 500 steps, all arms, was seen before this plan was written; there the arm *rare* had the lowest error in the rare direction of *copy*, and the joint fit was not yet good.

**Measures.** For every value of the evidence: the TV; the calibration error of the most probable answer, |confidence − chance of being right|, exact; the branch recall, the share of the answers with $p\ge0.05$ that get at least half of their probability; false acceptance, whether an impossible answer gets 0.05 or more (*copy* only). They are reported for the rare direction and by the frequency of the evidence, for trained and held-out masks. Joint TV and the average TV over all queries measure the average fit.

**What counts.** 20 seeds; 95 % intervals of the mean (Student's $t$), and of the paired difference between arms. The main cell is *copy*, $m=1/64$, four classes, random masks held out.

- *Hidden: yes* if the median joint TV of the joint arm is at most 0.05 and the lower end of the interval for its rare direction is at least 0.25. *No* if the upper end is below 0.25, otherwise *undecided*. If the joint TV is larger, the failure is not hidden and the cell does not answer the question.
- *Repaired* if the paired improvement in the rare direction has an interval above 0 and the mean error is at most half of the joint arm's. *Partly* if only the first holds, *harm* if the interval is below 0, otherwise *undecided*. The same is asked of the held-out masks of the direction alone.
- *At a price* is added if the interval of the change in average query TV goes above 0.02.

**Controls that must succeed**, or the program stops: the exact table has error 0, recall 1 and no false acceptance; the joint loss started at the exact parameters stays below 0.25 in the rare direction ($K=4$); with $m=1/2$ and eight classes the joint arm stays below 0.1. The table of counts, without a model, shows what the data allow.

**Sensitivity** in the main cell: rates 0.01 and 0.1, and four times the steps.

**Expected** (not a result): the joint arm fails, *rare* repairs it, *masks* and *worst* do little, since a mask averages over its evidence and a rare source weighs $m$ in each of them.

### Changes to the plan

None so far.
