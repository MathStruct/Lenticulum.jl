#implementation

> The ChainRules extension registers metadata queries and zero-buffer construction as discrete operations.
>
> Sources: code: `LenticulumCoreChainRulesCoreExt.jl`, `../src/gaussian_belief.jl`

## Element types

The inputs to `_compute_eltype` and `_zeros_like` determine the numeric type and array family.
The results are independent of the numerical values of those inputs, so these helpers have
zero tangents under reverse-mode AD.

## The erased-cotangent wrapper (LP-114, LC-L3)

`_unflatten_erased`'s pullback accepts its cotangent in three forms: a `Tangent{_Erased}`,
its backing `NamedTuple` `(tree = Δ,)`, or a raw tree cotangent handed over directly. The
first two are the box of the erased tree, the third is the tree's own cotangent — and when
the primal tree is itself a one-field `NamedTuple` named `tree`, the raw cotangent has the
same shape as the box. The pullback therefore decides by the primal (`like` is threaded to
`_erased_cotangent`): the wrapper is unwrapped unless the primal is of that shape, or when
the cotangent nests one `tree` level deeper than the primal, which is how a properly boxed
cotangent of such a primal looks (the levels are counted through thunks; review of Q40). A raw `(tree = [1.0, 2.0],)` cotangent of the primal
`(tree = [1.0, 2.0],)` used to be unwrapped to a bare vector and scattered into a zero
gradient; `test/lp114.jl` checks both forms on that primal and on an ordinary tree.
