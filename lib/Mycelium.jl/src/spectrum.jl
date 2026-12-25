# The spectrum of the linearised sweep at a fixed point of message passing (I14). See `spectrum.md`.

"""
    SweepSpectrum

What [`sweep_spectrum`](@ref) found: `values`, the eigenvalues of the linearised sweep, largest modulus first; `radius`, the
largest modulus; `errors`, for each value a bound on how far `values[i]` is from solving the eigenvalue equation (zero for the dense method);
`complete`, whether `values` are all `dimension` eigenvalues; and `residual`, how far the store was from a fixed point.
"""
struct SweepSpectrum
    values::Vector{ComplexF64}
    errors::Vector{Float64}
    radius::Float64
    residual::Float64
    dimension::Int
    complete::Bool
end

function Base.show(io::IO, ::MIME"text/plain", s::SweepSpectrum)
    print(io, "SweepSpectrum: ", s.complete ? "all " : "$(length(s.values)) of ", s.dimension, " eigenvalues, largest modulus ", round(s.radius; sigdigits = 5))
    isempty(s.values) && return
    if s.radius >= 1
        print(io, "\n  sweeps move away from this fixed point")
    elseif s.radius > 0
        print(io, "\n  near the fixed point one more digit takes ", ceil(Int, -1 / log10(s.radius)), " sweeps")
    end
    λ = s.values[1]
    print(io, "\n  slowest mode: ")
    if abs(imag(λ)) > 1e-6 * abs(λ)
        print(io, "complex, turns by ", round(rad2deg(abs(angle(λ))); digits = 1), "° per sweep")
    else
        print(io, real(λ) >= 0 ? "real and positive, the same direction in every sweep" : "real and negative, changes its sign with every sweep")
    end
end

# The Gaussian messages of a store as coordinates (η and the lower triangle of Λ), as (kind, edge, dimension). Points
# and absent information do not change near a fixed point and are left out.
function _spectrum_layout(s::MessageStore)
    layout = Tuple{Symbol,Int,Int}[]
    for (kind, msgs) in ((:to_factor, s.to_factor), (:to_variable, s.to_variable)), e in eachindex(msgs)
        m = msgs[e]
        (m === nothing || m.belief isa Union{LenticulumCore.DiracBelief,LenticulumCore.TrivialBelief}) && continue
        b = m.belief
        b isa LenticulumCore.GaussianBelief && eltype(b.η) <: Union{Float32,Float64} && eltype(b.Λ) === eltype(b.η) &&
            (_device_leaf(b) !== nothing || (b.η isa Vector && b.Λ isa _HostMatrix)) || throw(ArgumentError(
            "sweep_spectrum: the message on edge $e ($kind) is a $(typeof(b)); only Gaussian messages of Float32 or Float64, in host or device arrays, are supported"))
        push!(layout, (kind, e, length(b.η)))
    end
    return layout
end
# the messages' number type; Float32 if any is, since a sweep is then no more accurate than that
_spectrum_type(s::MessageStore, layout) = isempty(layout) || all(((k, e, _),) -> eltype((k === :to_factor ? s.to_factor : s.to_variable)[e].belief.η) === Float64, layout) ? Float64 : Float32
_spectrum_leaf(s::MessageStore, layout) = _first_device(Tuple((k === :to_factor ? s.to_factor : s.to_variable)[e].belief for (k, e, _) in layout))
function _spectrum_state(s::MessageStore, layout)
    x = _spectrum_type(s, layout)[]
    device = _spectrum_leaf(s, layout)
    device === nothing || return _spectrum_read(s, layout, device, x)
    for (kind, e, d) in layout
        b = (kind === :to_factor ? s.to_factor : s.to_variable)[e].belief
        append!(x, b.η)
        for j in 1:d, i in j:d
            push!(x, b.Λ[i, j])
        end
    end
    return x
end
# The same from a device: the messages are joined there and read in one transfer, however many there are.
function _spectrum_read(s, layout, device, x)
    parts = Any[]
    for (kind, e, _) in layout
        b = (kind === :to_factor ? s.to_factor : s.to_variable)[e].belief
        push!(parts, vec(_on_device(device, eltype(x).(b.η))), vec(_on_device(device, eltype(x).(_matrix(b.Λ)))))
    end
    joined, k = Array(reduce(vcat, parts)), 0
    for (_, _, d) in layout
        append!(x, view(joined, k+1:k+d)); k += d
        Λ = reshape(view(joined, k+1:k+d*d), d, d); k += d * d
        for j in 1:d, i in j:d
            push!(x, Λ[i, j])
        end
    end
    return x
end
# Write the coordinates back into the messages; to a device in one transfer, from which every message takes its part.
function _spectrum_write!(s, y, layout, device)
    _anderson_write!(s, y, layout)
    device === nothing && return s
    of(kind) = kind === :to_factor ? s.to_factor : s.to_variable
    joined = _on_device(device, reduce(vcat, [[b.η; vec(b.Λ)] for (kind, e, _) in layout for b in (of(kind)[e].belief,)])); k = 0
    for (kind, e, d) in layout
        m = of(kind)[e]
        of(kind)[e] = Message(LenticulumCore.GaussianBelief(joined[k+1:k+d], reshape(joined[k+d+1:k+d+d*d], d, d), m.belief.improper), m.iteration)
        k += d + d * d
    end
    return s
end
# A step for each coordinate: the largest entry of its message's η, or Λ; for a message that is zero the smallest of the others.
function _spectrum_scales(x, layout)
    w = similar(x); part = falses(length(x)); k = 0
    for (_, _, d) in layout
        for (len, isη) in ((d, true), (d * (d + 1) ÷ 2, false))
            r = k+1:k+len; k += len
            w[r] .= maximum(abs, view(x, r)); part[r] .= isη
        end
    end
    for isη in (true, false)
        r = part .== isη
        least = minimum(v for v in Iterators.flatten((w[r], (Inf,))) if v > 0)
        w[r .& (w .== 0)] .= isfinite(least) ? least : 1.0
    end
    return w
end

"""
    sweep_spectrum(store, g, schedule, ps, st; damping = 0, krylov = nothing, tol = nothing) -> SweepSpectrum

The eigenvalues of one sweep of `schedule`, linearised at the messages in `store`. Run inference to convergence first. Near a fixed point the
error of the messages is multiplied by this linear map in every sweep, so its largest modulus is the rate of convergence, and the kind of
the slowest eigenvalue says what could speed it up:

- real and near 1: the error shrinks in one direction, and momentum or [`AndersonSchedule`](@ref) shortens it;
- real and near ``-1``: the error alternates, and `damping` helps;
- complex: the error turns, as on a ring. Heavy-ball momentum diverges there for quite small coefficients; an order that carries messages round
  the loop within one sweep ([`spanning_tree_schedule`](@ref)) or Anderson mixing helps.

The effect of `damping` or of another schedule is computed by passing it: the fixed point is the same. `AndersonSchedule` and
`ResidualSchedule` are refused, since their sweeps are no fixed map.

By default the whole matrix is formed by central differences, two sweeps per coordinate. `krylov = k` takes `k` steps of Arnoldi's method instead
(two sweeps each) and returns `k` approximate eigenvalues, of which the outer ones settle first; look at `errors`.

Only Gaussian messages of `Float64` or `Float32` are varied, in host or device arrays (each sweep of a device store costs one transfer each way); in `Float32` expect about two correct digits. Points and trivial messages are constants; any other belief is refused. The store
is left unchanged. It is an error if a sweep still changes a message by more than `tol`, relative to its size: by default 1e-6, in `Float32` 1e-4.
"""
function sweep_spectrum(s::MessageStore, g::FactorGraph, schedule::AbstractSchedule, ps, st; damping::Real = 0.0,
                        krylov::Union{Nothing,Int} = nothing, tol::Union{Nothing,Real} = nothing)
    schedule isa Union{AndersonSchedule,ResidualSchedule} && throw(ArgumentError(
        "sweep_spectrum: the sweep of a $(nameof(typeof(schedule))) depends on more than the messages, so it has no linearisation; pass its inner schedule"))
    krylov === nothing || krylov >= 1 || throw(ArgumentError("sweep_spectrum: krylov must be at least 1"))
    layout = _spectrum_layout(s)
    x = _spectrum_state(s, layout); n = length(x)
    work, device = deepcopy(s), _spectrum_leaf(s, layout)
    function image(y)
        # every message is set again: a sweep may have replaced any of them
        for e in eachindex(s.to_factor), (to, from) in ((work.to_factor, s.to_factor), (work.to_variable, s.to_variable))
            m = from[e]; m === nothing || (to[e] = m)
        end
        _spectrum_write!(work, y, layout, device)
        sweep!(work, g, schedule, ps, st; damping)
        _spectrum_layout(work) == layout || throw(ArgumentError(
            "sweep_spectrum: a sweep added messages to the store; run inference with this schedule first"))
        return _spectrum_state(work, layout)
    end
    y = image(x)
    y == image(x) || throw(ArgumentError("sweep_spectrum: two sweeps from the same messages differ (a sampled message?), so there is no linearisation"))
    n == 0 && return SweepSpectrum(ComplexF64[], Float64[], 0.0, 0.0, 0, true)
    w = _spectrum_scales(x, layout)
    T = eltype(x)
    tol = something(tol, T === Float32 ? 1e-4 : 1e-6)
    residual = Float64(maximum(abs.(y .- x) ./ w))
    residual <= tol || throw(ArgumentError(
        "sweep_spectrum: a sweep still changes the messages by $residual relative to their size (tol = $tol); run inference to convergence first"))
    # the derivative along v, in coordinates divided by w; from one side where the other is no valid set of messages
    function along(v)
        h = cbrt(eps(T)) / maximum(abs, v)
        ahead = image(T.(x .+ h .* w .* v))
        behind = try
            image(T.(x .- h .* w .* v))
        catch e
            e isa Union{ArgumentError,DomainError,LinearAlgebra.PosDefException,LinearAlgebra.SingularException} || rethrow()
            return Float64.(ahead .- y) ./ (h .* w)
        end
        return Float64.(ahead .- behind) ./ (2h .* w)
    end
    if krylov === nothing || krylov >= n
        A = reduce(hcat, (along([i == j ? 1.0 : 0.0 for i in 1:n]) for j in 1:n))
        values = LinearAlgebra.eigvals(A)
        errors, complete = zeros(n), true
    else
        values, errors, complete = _arnoldi(along, n, krylov, 10eps(T)^(2 / 3))
    end
    order = sortperm(values; by = abs, rev = true)
    values = ComplexF64.(values[order])
    return SweepSpectrum(values, errors[order], abs(values[1]), residual, n, complete)
end

# Ritz values of `k` Arnoldi steps from a fixed starting vector, with their residual norms.
function _arnoldi(along, n, k, floor_)
    V = zeros(n, k + 1); H = zeros(k + 1, k)
    v = [sin(1.0 + 1.7i) + cos(0.3i^2) for i in 1:n]
    V[:, 1] = v ./ LinearAlgebra.norm(v)
    m = k
    for j in 1:k
        u = along(V[:, j]); size0 = LinearAlgebra.norm(u)
        for _ in 1:2                                     # Gram–Schmidt twice, to keep the basis orthogonal
            c = V[:, 1:j]' * u
            H[1:j, j] .+= c; u .-= V[:, 1:j] * c
        end
        H[j+1, j] = LinearAlgebra.norm(u)
        # an invariant subspace, up to the accuracy of the differences
        H[j+1, j] <= floor_ * max(size0, eps()) && (m = j; H[j+1, j] = 0.0; break)
        V[:, j+1] = u ./ H[j+1, j]
    end
    E = LinearAlgebra.eigen(H[1:m, 1:m])
    errors = [H[m+1, m] * abs(E.vectors[m, i]) / LinearAlgebra.norm(E.vectors[:, i]) for i in 1:m]
    return E.values, errors, false
end
