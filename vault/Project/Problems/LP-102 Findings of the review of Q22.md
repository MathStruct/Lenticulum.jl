#problem

> **Status: closed (2026-11-28).** Q22 (beliefs in the message store without their `Message` box, written
> by the session), reviewed by Mistral. Headless approval refused every shell call, so the review is a
> reading of the code: no defect found, one deliberate behaviour change named, four suspicions. Its three
> probes were written but not run; the session ran them on the change and on `dev-danielb` before it. Their
> failures are the probes' own (they fail the same way, or worse, on the old code). No defect reproduced.
> Related: [[Backlog Q Quality and Engineering]] (Q22), [[LP-101 Findings of the review of Q2|LP-101]].

> Sources: Mistral Large 4 (`vibe --agent review`, \$0; answer, probes and the session's runs of them in
> `../Lenticulum.jl-Review-2026-11-28/q22/`: `run_*.log` on the change, `base_*.log` on `253a44ab2`);
> code: `lib/Mycelium.jl/src/blocks.jl` (`EdgeMessages`), `lib/Mycelium.jl/ext/MyceliumChainRulesCoreExt.jl`,
> `lib/MyceliumLearning.jl/ext/MyceliumLearningChainRulesCoreExt.jl`; tests `lib/Mycelium.jl/test/blocks.jl`, `store_ad.jl`

| # | finding or probe | right? | what was done |
|---|---|---|---|
| 1 | Assigning anything but a `Message` or `nothing` to the store now throws, where the old `Vector{Any}` took any value | right, deliberate: a raw belief read back failed on `.belief` before; no caller in `lib/` assigns anything else (Mistral checked every assignment) | documented in the docstring and `blocks.md`; tested in `blocks.jl` |
| 2 | Suspicion: `_edge_tangent` and `_store_messages` give `nothing` for an edge without cotangent, where ChainRules' zero is `ZeroTangent()`; `+` with another array cotangent could throw | not reproduced: the old cotangents had `nothing` entries too (Zygote's form), and Zygote's `accum` takes them; the gradient suites of Mycelium and MyceliumLearning and Lenticulum's slow tier pass | none |
| 3 | Suspicion: no unit test drives `_belief(::EdgeMessages, e)` under reverse AD | right | `lib/Mycelium.jl/test/store_ad.jl`: Zygote through `_belief` equals Zygote through `m[e].belief` and ForwardDiff on a store built inside the differentiated function; a structural cotangent of `beliefs` becomes per-edge `Message` cotangents (from the session's corrected version of `probe_ad.jl`, `session_ad.jl`) |
| 4 | Suspicion: the new budget (3,060,000 B) rests on the note's measurement | checked: the fast tier's budget test passes on it | none |
| 5 | `anderson.jl` and `edits.jl` still build a `Message` per access | right, outside the hot readers of the row | none (they run once per acceleration step or per edit) |
| 6 | `probe_store.jl` on the change: 20 passed, one failure, one error | the probe's: it compares `_message_ref` by `==` with a `Message` of a new `DiracBelief([1.0])` (a different array, so not egal; it fails the same on the old code), and calls `Adapt.ConditionalDiscriminator`, which does not exist | none |
| 7 | `probe_inference.jl`: 7 failures against its dense oracle | the probe's: the same 7 fail on `dev-danielb` before the change (`base_inference.log`) | none |
| 8 | `probe_ad.jl`: one error | the probe's: `only` of a two-element gradient | corrected as `session_ad.jl` (3 passed), kept as row 3's test |

Not probed by anyone: the store on a GPU in the other packages (`Adapt.adapt_structure` maps `beliefs` as it
mapped `msgs`; Mycelium's device tests passed on JLArrays and on CUDA, 71 tests; the other packages' device tests were not run on CUDA), and Enzyme or Mooncake through a sweep
(the AD matrix of Mycelium and MyceliumLearning passed, which differentiates factor-level fixtures and the free
energy after `infer!`).
