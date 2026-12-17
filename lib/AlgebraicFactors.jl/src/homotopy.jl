"""
    HomotopyBranches(; real_tol=1e-8, singular_tol=1e-8, certify=true)

Use all isolated roots for a square PolynomialFactor target, after loading
`HomotopyContinuation`. Pass as `PolynomialFactor(...; branches=HomotopyBranches())`;
`:single` remains the default. Reality means max(abs(imag(root))) ≤ real_tol.
Singularity uses σmin(Ju) ≤ singular_tol*max(1,σmax(Ju)), or HC's singular flag.
Singular roots are reported but never weighted. A regular real root whose site
precision fails the core's properness check is reported and weighted exactly as a
singular root: it cannot supply a normalised mixture component. Inference throws
if there are no regular real roots; inspect `polynomial_branches` for diagnostics
even then.
Only proper Gaussian or trivial (Lebesgue-flat) target priors are supported.
Certification uses HC's interval/Krawczyk certificates, not α-theory.
"""
struct HomotopyBranches
    real_tol::Float64
    singular_tol::Float64
    certify::Bool
    function HomotopyBranches(;real_tol=1e-8,singular_tol=1e-8,certify=true)
        all(t->isfinite(t)&&t>0,(real_tol,singular_tol)) || throw(ArgumentError("tolerances must be finite and positive"))
        new(real_tol,singular_tol,certify)
    end
end

"""
    polynomial_branches(f, target, inputs, prior, ps; method=HomotopyBranches())

Inspect a square polynomial solve. Requires `using HomotopyContinuation`.
Returns `roots` (distinct finite candidates, with real/singular/certified flags,
`detJu`, `A`, site, posterior component and weight), `paths` (including failed
and at-infinity flags), `weights`, `components`, `likelihood`, and `posterior`.
Unweighted roots have zero weight; absent mixtures are `nothing`. Device
coefficients, inputs and priors make one host round trip for the symbolic solve,
and the returned beliefs come back on the input's device.

For regular real roots, S=Ju⁻¹ A Ju⁻ᵀ and posterior weights are proportional to
N(root; μ,P+S)/abs(detJu), or 1/abs(detJu) for a Lebesgue-flat prior, computed
in log space. The extrinsic likelihood is a mixture of *normalised* branch
sites N(root,S), with masses proportional to 1/abs(detJu). Mycelium's overlap
reweighting then reproduces the posterior. Its masses differ from posterior
masses, as required to avoid applying the prior twice.

This is a root-local Gaussian approximation, not the exact nonlinear posterior
at finite noise. Positive-dimensional square systems are outside its contract;
path diagnostics and individual certificates do not certify completeness.
"""
function polynomial_branches(f,target,inputs,prior,ps;method=HomotopyBranches())
    return _polynomial_branches(method,f,target,inputs,prior,ps)
end
_polynomial_branches(args...) = throw(ArgumentError("load HomotopyContinuation with `using HomotopyContinuation` to enumerate polynomial branches"))
_homotopy_message(args...) = throw(ArgumentError("load HomotopyContinuation with `using HomotopyContinuation` to enumerate polynomial branches"))

"""
    branch_entropy_bounds(m::MixtureBelief)

Return `(label_entropy, lower, upper)` in nats for a proper Gaussian mixture:
Σw H(component) ≤ H(mixture) ≤ Σw H(component)+H(w). No exact mixture entropy
or game-level entropy is implied. Zero masses contribute zero to H(w).
"""
function branch_entropy_bounds(m::LenticulumCore.MixtureBelief)
    w = LenticulumCore.mixture_weights(m)
    # Zero mass contributes zero (0 log 0 = 0) elementwise, in one broadcast and
    # one reduction, so device weights are never scalar-indexed (AF-M4-device).
    h = -sum(ifelse.(iszero.(w), zero(eltype(w)), w .* m.logw))
    hs = map(m.components) do c
        c isa LenticulumCore.GaussianBelief && LenticulumCore.isproper(c) ||
            throw(ArgumentError("entropy bounds require proper Gaussian components"))
        q = length(c.η)
        # Core's convention: the precision is its symmetric part (LP-019 fifth review).
        # The entropy constant stays in the precision's element type (AF-M4-precision),
        # and the log-determinant takes the device-safe symmetric route (AF-M4-device).
        ld = LenticulumCore._symmetric_logdet(LenticulumCore._symmetric_part(c.Λ))
        (q*(1+LenticulumCore._log2π(typeof(ld)))-ld)/2
    end
    # the two reductions meet on the weights' device (AF-M4-device)
    lower = sum(w .* LenticulumCore._on_device(LenticulumCore._device_leaf(w), hs))
    return (label_entropy=h,lower=lower,upper=lower+h)
end
