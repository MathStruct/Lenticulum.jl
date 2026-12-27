#implementation

> Numeric Lux parameter trees share one flatten/rebuild implementation between core
> derivatives, ImplicitLayers and VariationalDiffusion.

> Sources: original implementation; code: `parameter_tree.jl`, `../test/parameter_ad.jl`, `../../VariationalDiffusion.jl/ext/VariationalDiffusionDifferentiationInterfaceExt.jl`
>
> Theory (CT-ML wiki): [Parametric Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Parametric-Lens)

Tuple/NamedTuple fields are traversed depth first, arrays in column-major order.
Offsets and shapes are computed outside the differentiated function. Rebuilding only
views and reshapes the active vector, preserving its element type (including duals),
container keys, scalar leaves and empty subtrees. Gradients use the same reconstruction.

These are internal helpers, not a general Functors/ComponentArrays protocol. Leaves must
be numeric scalars or arrays, with tuple/NamedTuple containers. Mixed numeric types
promote to one vector element type; empty containers are neutral, so they cannot
widen Float32 parameters to Float64. The core tests check this case. `_flatten` allocates alongside the first array leaf,
preserving VariationalDiffusion's device behaviour. `_flatten_active` uses functional
concatenation when a DEQ solve is nested inside an outer reverse-mode tape. Array
leaves are copied before concatenation so rebuilt views do not introduce array/view
unions into Enzyme's type analysis; see `ImplicitLayers.jl/test/parameter_ad.jl`. Mutating
`copyto!` during that flatten would break Zygote. The JLArrays subset of this nested solve path is tested below. Core tree gradients and VD regression tests exercise the shared code.

## LP-011 implementation (2026-10-27)

`_freeze_paths` normalises one path, several paths, or `:all`;
`_trainable_indices` validates every selected subtree and computes its active numeric
coordinates in the existing flatten order. Optimiser state allocates only these
coordinates. `stop_gradient` is identity on primal values with optional ForwardDiff
and ChainRules zero-derivative rules. Shape/index computations are nondifferentiable.

Evidence: `lib/MyceliumLearning.jl/test/gradient_couplings.jl` and
`test/gradient_couplings.jl`. API, mixed Jacobians, costs and unsupported combinations
are specified in [[gradient_couplings]] and [[L-SPEC-002 Stop Gradient]].


## Device empty branches (LP-002 batch B, 2026-10-27)

Functional flattening dispatches through the first array leaf's storage. CPU
concatenation keeps its prior arithmetic. The GPUArraysCore extension removes
empty concatenation parts: an empty tuple otherwise introduces host `Float64[]`,
selects a host `vcat` and scalar-indexes the active device array. An all-empty
device tree retains a copied empty device leaf and its element type. Array views
from parameter reconstruction use the same device path. No active numeric value
is inspected to select the storage behavior.

`lib/ImplicitLayers.jl/test/device_arrays.jl` checks nested empty branches and
all-empty device arrays in Float32/Float64, including solved-state parameter
gradients under ForwardDiff/Zygote against dense closed forms. Scalar parameter
leaves remain unsupported on device vectors; use one-element arrays. The final
full Core and dependent package runs verify the shared CPU helper too.

## The reverse rule of the flattening (Q57)

`_flatten_active` has a `ChainRulesCore` rule for host trees whose first leaf is a number or an `Array`: every
leaf gets its slice of the cotangent, projected onto the leaf. Trees with a device leaf, and trees that begin with another array (a view, a `Diagonal`), use the
generic adjoints as before. Tested in `test/parameter_ad.jl` against the gradients of a sum over the leaves.

## Active empty branches (P33)

The CPU `_flatten_active_tree` now removes empty concatenation parts as the device
extension already does. Empty subtrees in any position, including nested empty branches,
are neutral: nonempty leaves alone determine promotion and traversal order. A wholly empty
CPU tree may still return `Float64[]`; an all-empty device tree retains its copied device
leaf as before. `_flatten` and rebuilding are unchanged, including allocation alongside the
first array leaf with `similar`.

Evidence: `test/parameter_ad.jl`, "P33 active flatten: empty branches are neutral", checks
Float32/Float64 order, type, nested/all-empty trees and ForwardDiff/Zygote derivatives.
`../../MyceliumLearning.jl/test/element_type.jl` checks accelerated EM with a fixed factor's
empty parameter subtree, including a shared mean learned from sixty observations. The
flatten contract is still restricted to numeric leaves and tuple/NamedTuple containers;
this change adds no device scalar-leaf support or new AD backend.

## Trees with a field per factor (I1, 2026-11-22)

A graph-wide tree has one field per factor, and its type changes with every structure. Code
specialised on it compiles again for every structure, so what runs on it is written to compile
once: `offset_tree` takes a loop under `@nospecialize` for a tree wider than 32 fields (the recursion
on the tuple's tail infers one tuple type per step, O(keys²) of compilation: 2.4 s of a Zygote
replay's first call on a 61-factor chain; the first call on a 960-field tree now takes 0.02 s). A
narrower tree keeps the recursion, whose type is inferred to a constant: ImplicitLayers' solves call
`offset_tree` inside code Enzyme differentiates, and the loop broke them
(`EnzymeRuntimeActivityError`); so did a loop in `_eltype`, which stays a splat. And `_unflatten` has a Zygote rule
(`ext/LenticulumCoreChainRulesCoreExt.jl`) that adds each leaf's cotangent into its slice of one
vector (of θ's element type promoted with the cotangents', LP-076), where Zygote mapped its
generic tuple adjoints over the tree. The rule is on the top-level
call only: on `_rebuild` it would apply at every level and give a cotangent as long as θ per
subtree. Same values and types as before: `test/i1.jl` compares `offset_tree` with the old
recursion on random trees and the rule with ForwardDiff, with cotangents that leave fields out,
zeros and thunks. The graph drivers' ForwardDiff calls take a fixed dual type (`energy.md`, §6).
The rule is not exercised on device arrays by a test (`view(dθ, r) .+= Δ` is written for them).

## ForwardDiff detachment (LP-113)

`stop_gradient` used to strip just the outer ForwardDiff dual and miss several belief
containers. It now strips every layer, recurses into complex components and structured arrays,
and detaches the stored numeric fields of the supported beliefs and graded energies.
`LP-113 LC-H2` checks the resulting gradients and the existing Gaussian method.

## Mixed-device trees (LP-114, LC-L2)

Both flattens allocate on the device of the **first device leaf** when a tree has one,
whatever the leaf order, and copy host leaves there in leaf order; an all-host tree still
gives a host `Vector`. Before, `_flatten` took the first array leaf's storage — a host leaf
before a device leaf put the flat vector on the host — and `_flatten_active`'s device
concatenation scalar-indexed when a host leaf preceded a device one. The device
`_flatten_active_tree` flattens each part and then moves it onto the leaf's device before
`vcat`, so a scalar leaf's one-element host vector moves too (review of Q40).
`test/lp114.jl` checks both leaf orders on JLArrays with scalar indexing disabled.

## Q48 storage transfers and Enzyme detachment

Device flattening drops empty parts before any transfer. The ChainRules transfer
pullback sends each cotangent back to the original leaf's storage.

The EnzymeCore extension preserves the primal identity of `stop_gradient`. It
allocates fresh zero return shadows for forward and split reverse calls, one per
lane. The reverse rule returns zero for active scalars and leaves input shadows
untouched. Mixed mutable+active inputs work inline at width 1; batched reverse
mode on a mixed mutable+active input hits an upstream Enzyme 0.13.221 compiler
assertion (`n_shadow_roots == n_primal_roots + 1`) before the rule runs.
