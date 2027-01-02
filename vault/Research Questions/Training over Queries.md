#overview #comparison

> Does a good average joint fit hide a failed direction, and does training over queries repair it? One small learner, trained on the joint
> law and on sampled queries with the same number of gradients, and scored exactly on every query (backlog L37). The joint fit does hide it.
> Sampling queries does not repair it, nor does weighting the worst mask; giving rare evidence more weight does, and it does so for the joint loss as well.

> Sources: original to this vault; Sagawa, Koh, Hashimoto & Liang, *Distributionally Robust Neural Networks for Group Shifts*, ICLR 2020 (Algorithm 1, the weights of the arm *worst*; `sagawa2020groupdro`); code: `bench/query_training.jl`. The setting is that of [[Relation and Clock Experiments#^prop-conditional|the bound for rare evidence]] (F22) and [[RQ-018 Compatible Conditional Measures|RQ-018]], the fixtures are from [[Small Adversarial Cases for Relational Models]], the learner is from [[Exchanging Beliefs Between Frozen Models]] §6.
>
> Bibliography: [[Bibliography#^sagawa2020groupdro|Sagawa et al. 2020]]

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

- **Equal compute.** Every step has 256 gradients of a log marginal, full and masked ones counted alike, so the joint arm sees 256 examples a step and the others 128. This is not equal time. The program counts them and stops if two arms differ. There are 4000 steps.
- **Rare branches are reweighted through the evidence**, not through the answer: a weight that depends on the answer would change the conditional law that is learned.
- **The worst polarity is the worst mask**, measured by the loss above the conditional entropy in the data. The plain loss would only find the mask with the most uncertain answer.

**Settings.** The rate 0.03 is multiplied by 0.3 after each quarter. The schedule is that of `bench/symmetry_learner.jl`, whose rate is 0.003. A pilot on other seeds looked at the joint arm only: its joint error, and its rare direction for $m=1/2$. It covered the rates 0.01, 0.03 and 0.1 with 4000 and 16,000 steps, and gave no reason to change them. A smoke run with two seeds and 500 steps, all arms, was seen before this plan was written; there the arm *rare* had the lowest error in the rare direction of *copy*, and the joint fit was not yet good.

**Measures.** For every value of the evidence: the TV; the calibration error of the most probable answer, |confidence − chance of being right|, exact; the branch recall, the share of the answers with $p\ge0.05$ that get at least half of their probability; false acceptance, whether an impossible answer gets 0.05 or more (*copy* only). They are reported for the rare direction and by the frequency of the evidence, for trained and held-out masks. Joint TV and the average TV over all queries measure the average fit.

**What counts.** 20 seeds; 95 % intervals of the mean (Student's $t$), and of the paired difference between arms. The main cell is *copy*, $m=1/64$, four classes, random masks held out.

- *Hidden: yes* if the median joint TV of the joint arm is at most 0.05 and the lower end of the interval for its rare direction is at least 0.25. *No* if the upper end is below 0.25, otherwise *undecided*. If the joint TV is larger, the failure is not hidden and the cell does not answer the question.
- *Repaired* if the paired improvement in the rare direction has an interval above 0 and the mean error is at most half of the joint arm's. *Partly* if only the first holds, *harm* if the interval is below 0, otherwise *undecided*. The same is asked of the held-out masks of the direction alone.
- *At a price* is added if the interval of the change in average query TV goes above 0.02.

**Controls that must succeed**, or the program stops: the exact table has error 0, recall 1 and no false acceptance; the joint loss started at the exact parameters stays below 0.25 in the rare direction ($K=4$); with $m=1/2$ and eight classes the joint arm stays below 0.1. The table of counts, without a model, shows what the data allow.

**Sensitivity** in the main cell: rates 0.01 and 0.1, and four times the steps.

**Expected** (not a result): the joint arm fails, *rare* repairs it, *masks* and *worst* do little, since a mask averages over its evidence and a rare source weighs $m$ in each of them.

### Changes to the plan

After the first full run, 2026-12-31:

- **Two arms added**, to separate the queries from the weights. *Balanced* is the joint loss on data in which both sources have the same weight. *Restored* is that model times a factor on $S$ which gives $S$ its frequency in the data again. Both have the same number of gradients. They were run for four and eight classes, $m<1/2$, random masks. Unlike the arm *rare* they use the knowledge that $S$ is the evidence that matters.
- **False acceptance is left blank in *weights***, where no answer is impossible. The first run printed 0.
- The final run repeats the first one: all its other means and intervals are the same to the four digits written.

## 2. Result

2026-12-31, Julia 1.13.4, 4 CPU cores, 4.5 minutes. 48 cells of 20 seeds, and three more for the sensitivity. Tables: `bench/data/query_training/cells.tsv` (all cells), `bins.tsv` (by the frequency of the evidence, four classes), `seeds.tsv` (the main cell, each seed). All controls passed. Every run had 1,024,000 gradients of a log marginal and took 0.20 to 0.22 s in the mean of each arm.

### The main cell

*copy*, $m=1/64$, four classes, random masks held out. Mean and 95 % interval; the last four columns are for the rare direction. *Failed* counts the seeds with a TV of 0.25 or more there.

| arm | joint TV | average query TV | TV, rare direction | failed | branch recall | false acceptance | calibration error |
|---|---|---|---|---|---|---|---|
| table of counts | 0.014 | 0.008 | 0.042 [0.038, 0.047] | 0/20 | 0.90 | 0.00 | 0.037 |
| joint, from the exact start | 0.013 | 0.007 | 0.036 [0.032, 0.040] | 0/20 | 0.92 | 0.00 | 0.032 |
| joint | 0.021 | 0.014 | 0.423 [0.315, 0.531] | 14/20 | 0.59 | 0.79 | 0.317 |
| masks | 0.020 | 0.013 | 0.365 [0.245, 0.484] | 11/20 | 0.65 | 0.67 | 0.274 |
| worst | 0.020 | 0.014 | 0.391 [0.275, 0.507] | 12/20 | 0.62 | 0.73 | 0.294 |
| rare | 0.051 | 0.031 | 0.072 [0.030, 0.114] | 2/20 | 0.89 | 0.04 | 0.062 |
| balanced | 0.500 | 0.132 | 0.064 [0.026, 0.102] | 2/20 | 0.90 | 0.05 | 0.053 |
| restored | 0.048 | 0.035 | 0.064 [0.026, 0.102] | 2/20 | 0.90 | 0.05 | 0.053 |

- **Hidden: yes.** The joint fit is off by 0.021 in TV, close to the 0.014 of the counts, and in 14 of 20 seeds its distance from the right answer to a question about the rare source is 0.25 or more in TV (which answer it gives instead was not measured).
- **Masks and worst: undecided**, with means far from repair (11 and 12 failed seeds). **Rare: repaired, at a price.** On the held-out masks alone the verdicts are the same (0.431 for joint, 0.368, 0.399 and 0.064).
- **The price comes from two seeds.** In 18 seeds of *rare* the common source is nearly as good as in the joint fit (TV at most 0.014, against 0.010); in the other two both sources are wrong, by 0.17 and 0.33. *Restored* has two such seeds as well.
- **The failure is one of the search.** Four classes represent the world, and the joint loss started at the exact parameters stays there. A likely reason is that the rare source's gradient, of size $m$, does not pull a class out of the common pattern in the time given; this was not looked at directly. With four times the steps 10 of 20 seeds still fail, for *masks* and *worst* too.

By the frequency of the evidence, TV / false acceptance, all evidence values counted once, on the held-out masks:

| frequency of the evidence | counts | joint | masks | worst | rare |
|---|---|---|---|---|---|
| ≥ 0.1 | 0.007 / 0.00 | 0.009 / 0.00 | 0.009 / 0.00 | 0.009 / 0.00 | 0.029 / 0.05 |
| 0.01 to 0.1 | 0.019 / 0.00 | 0.051 / 0.05 | 0.045 / 0.04 | 0.047 / 0.04 | 0.043 / 0.05 |
| 0.001 to 0.01 | 0.040 / 0.00 | 0.294 / 0.57 | 0.263 / 0.47 | 0.279 / 0.51 | 0.068 / 0.04 |
| < 0.001 | 0.131 / 0.12 | 0.478 / 0.86 | 0.430 / 0.85 | 0.436 / 0.85 | 0.118 / 0.25 |

### It is the weights, not the queries

*Restored* never sees a query. In all twelve cells where it was run its mean error in the rare direction is within 0.03 of that of *rare*, or lower. *Masks* sees queries, with the natural frequencies, and is not called repaired in any of the 48 cells; neither is *worst*. This was expected of the loss: averaged over its evidence, a mask that contains $S$ still gives the rare source the weight $m$. The worst mask has the same defect, so a worst-polarity objective needs groups of evidence, not only of masks.

### The other cells

TV in the rare direction, random masks held out, failed seeds of 20 in brackets:

| world, classes | $m$ | counts | joint | masks | worst | rare | restored |
|---|---|---|---|---|---|---|---|
| copy, 4 | 1/8 | 0.017 (0) | 0.159 (5) | 0.102 (3) | 0.158 (5) | 0.029 (1) | 0.053 (2) |
| copy, 4 | 1/512 | 0.148 (0) | 0.637 (20) | 0.589 (20) | 0.610 (20) | 0.216 (5) | 0.144 (1) |
| copy, 8 | 1/64 | 0.042 (0) | 0.153 (3) | 0.093 (1) | 0.116 (2) | 0.044 (0) | 0.040 (0) |
| copy, 8 | 1/512 | 0.148 (0) | 0.415 (18) | 0.376 (16) | 0.396 (15) | 0.159 (0) | 0.141 (0) |
| weights, 4 | 1/8 | 0.035 (0) | 0.166 (9) | 0.155 (9) | 0.141 (8) | 0.074 (3) | 0.056 (2) |
| weights, 4 | 1/64 | 0.110 (0) | 0.269 (14) | 0.281 (15) | 0.269 (14) | 0.161 (5) | 0.109 (1) |
| weights, 4 | 1/512 | 0.301 (14) | 0.515 (20) | 0.453 (20) | 0.454 (19) | 0.333 (13) | 0.291 (13) |

- **Spare classes help the joint fit.** With eight of them it is not hidden at $m=1/64$ by the criterion, though 3 of 20 seeds fail, and *rare* is as good as the counts at no price in *copy*.
- **Too few classes cannot be repaired.** With three, *rare* helps the rare source in *copy* by giving up the common one in part of the seeds: at $m=1/64$ the rare direction falls from 0.596 to 0.358, and the common source rises from 0.006 to 0.221.
- **With the whole direction held out** *rare* still repairs *copy* at four classes and $m=1/64$ (0.140, 4 failed seeds, against 0.423): the masks that observe $A$ and $Z$ and ask for $S$ contain the same relation, and are mostly among the trained ones. In *weights* it does not: at $m=1/64$ it is undecided (0.241 against 0.269), and *harm* in two cells (three classes at 1/64, eight at 1/512). A direction that nobody asks for is not safe under query training.
- **At $m=1/512$ in *weights* the data are the limit.** Eight samples do not fix a weight; the table of counts fails in 14 seeds too.
- **Sensitivity.** With the rates 0.01 and 0.1 the main cell stays *hidden: yes* and *rare* repaired at a price. With four times the steps *hidden* is undecided: the mean is 0.305, but the interval starts at 0.176. There *worst* is called *harm* for a difference of about 0.001, which only shows that both arms end in nearly the same place. The numbers of these three sensitivity runs (10 of 20, 0.305, 0.176) were printed by that run and are in no stored table; the script writes them to `sensitivity.tsv` since 2027-01-02, and the run was not repeated.

### Answer

For this learner, yes to the first half: a joint fit about 0.02 away from the truth in TV hid a direction that was wrong in most seeds. To the second half: training over queries alone did not repair it. Weighting the evidence by its inverse frequency did, with or without queries. In practice: score rare evidence separately, and if it fails, give it weight in the loss and restore its frequency by a factor afterwards.

### Not covered

One learner with exact marginals, and 32 states; whether a network behaves the same is not measured. A learner without a tractable joint law cannot choose the joint loss, and that is where training on queries is needed for another reason. Evidence was reweighted by counting it, which does not carry over to continuous evidence or to evidence never seen. Not tried: several starts, annealing, weights between uniform and 1/frequency, a worst case over evidence, another step for the weights of *worst*. The verdicts of the 48 cells are not corrected for their number; the main cell was named in advance.
