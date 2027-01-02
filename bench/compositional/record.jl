# One run as one row, and nothing lost: status, claim, verdict and measures of the compositional benchmark (`PROTOCOL.md`).

const COLUMNS = (:family, :case, :seed, :method, :status, :claim, :verdict, :expected, :err_mean, :err_sd, :err_logz, :err_prob,
                 :err_logodds, :err_abs, :sweeps, :time_s, :compile_s, :alloc_bytes, :detail)

"What a method returns. `NaN` or `nothing`: not answered. `claim`: `:exact`, `:converged` or `:none`."
answer(; mean = nothing, sd = nothing, logz = NaN, prob = nothing, claim = :none, sweeps = nothing, converged = true, detail = "") =
    (; mean, sd, logz, prob, claim, sweeps, converged, detail)
struct Skip <: Exception
    why::String
end

"Collects warnings, also those with `maxlog`, so that a warned answer can be told from a silent one."
struct Warnings <: Logging.AbstractLogger
    texts::Vector{String}
end
Logging.min_enabled_level(::Warnings) = Logging.Warn
Logging.shouldlog(::Warnings, args...) = true
Logging.handle_message(l::Warnings, level, message, args...; kwargs...) = (push!(l.texts, string(message)); nothing)

worst(f, a, b) = maximum(((x, y),) -> isnan(x) ? 0.0 : f(x, y), zip(a, b); init = 0.0)      # NaN: not answered
logit(p) = log(p) - log1p(-p)
"Errors against the reference; `nothing` for what the method does not answer. A coordinate that is exactly known counts absolutely."
function errors(a, ref)
    known(s) = s < 1e-30 ? 1.0 : s
    mean = a.mean === nothing ? nothing : maximum(abs.(a.mean .- ref.mean) ./ known.(ref.sd))
    sd = a.sd === nothing ? nothing : maximum(abs.(a.sd .- ref.sd) ./ known.(ref.sd))
    logz = isnan(a.logz) || isnan(ref.logz) ? nothing : abs(a.logz - ref.logz)
    prob = a.prob === nothing ? nothing : worst((p, q) -> abs(p - q), a.prob, ref.prob)
    odds = a.prob === nothing ? nothing : worst((p, q) -> abs(logit(clamp(p, 0, 1)) - logit(q)), a.prob, ref.prob)
    return (; mean, sd, logz, prob, odds)
end
grade(e, exact = 1e-6) = e <= exact ? "exact" : e <= 0.1 ? "close" : "wrong"
oneline(s) = first(replace(s, r"\s+" => " "), 160)

finite(a) = all(x -> x === nothing || all(isfinite, x), (a.mean, a.sd)) && !isinf(a.logz) &&
            (a.prob === nothing || all(p -> isnan(p) || 0 <= p <= 1 + 1e-9, a.prob))

"""
Run `method()` once and make its row. `ref === nothing` means that the instance has no answer, and a refusal is right.
"""
function run_row(family, case, seed, method, f, ref; exact = 1e-6)
    base = (; family, case, seed, method, expected = ref === nothing ? "refusal" : "answer")
    log = Warnings(String[])
    local out
    try
        out = Logging.with_logger(() -> @timed(f()), log)
    catch e
        e isa InterruptException && rethrow()
        why = oneline(e isa Skip ? e.why : sprint(showerror, e))
        status = e isa Skip ? "skipped" : e isa Union{ArgumentError,DomainError} ? "refused" : "error"
        verdict = status == "refused" ? (ref === nothing ? "right" : "needless") : ""
        return (; base..., status, claim = "none", verdict, detail = why)
    end
    a = out.value
    warned = isempty(log.texts) ? "" : "warned: " * first(log.texts)
    detail = oneline(join(filter(!isempty, (warned, a.detail)), "; "))
    base = (; base..., sweeps = a.sweeps, time_s = max(out.time - out.compile_time, 0.0), compile_s = out.compile_time, alloc_bytes = out.bytes)
    finite(a) || return (; base..., status = "error", claim = "none", verdict = "wrong", detail = oneline("not finite; " * detail))
    claim = !a.converged || !isempty(warned) ? "none" : String(a.claim)
    status = a.converged ? "ok" : "not_converged"
    ref === nothing && return (; base..., status, claim, verdict = "wrong", detail = oneline("answered although no answer exists; " * detail))
    e = errors(a, ref)
    verdict = grade(maximum(x -> x === nothing ? 0.0 : x, (e.mean, e.sd, e.logz, e.prob)), exact)
    return (; base..., status, claim, verdict, err_mean = e.mean, err_sd = e.sd, err_logz = e.logz, err_prob = e.prob, err_logodds = e.odds, detail)
end

cell(::Nothing) = ""
cell(x::AbstractFloat) = @sprintf("%.6g", x)
cell(x) = replace(string(x), r"[\t\r\n]" => " ")
write_header(io) = println(io, join(COLUMNS, '\t'))
write_row(io, r) = println(io, join((cell(get(r, c, nothing)) for c in COLUMNS), '\t'))
"Rows are written as soon as they exist, so that an interrupted run keeps them."
const SINK = Ref{IO}(devnull)
keep(r) = (write_row(SINK[], r); flush(SINK[]); r)
