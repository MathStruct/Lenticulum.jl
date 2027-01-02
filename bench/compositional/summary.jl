# The summary of the compositional benchmark from its rows alone: julia bench/compositional/summary.jl <file.tsv>
using Printf: @printf, @sprintf

output_folder(args) = mkpath(something((a[7:end] for a in args if startswith(a, "--out="))...,
    get(ENV, "OUT", get(ENV, "LENTICULUM_SMOKE", "false") == "true" ? mktempdir(; cleanup = false) : joinpath(@__DIR__, "results"))))

function read_rows(path)
    lines = filter(l -> !startswith(l, "#"), readlines(path)); head = Symbol.(split(first(lines), '\t'))
    return [Dict(zip(head, String.(split(l, '\t')))) for l in lines[2:end]]
end
number(r, k) = (s = get(r, k, ""); isempty(s) ? NaN : parse(Float64, s))
median_(v) = (n = length(v); (v[(n+1)÷2] + v[n÷2+1]) / 2)
"The largest rank k ≥ 1 whose interval [v[k], v[n+1-k]] covers the median with at least 95 %, or 1."
function rank_(n)
    below(k) = sum(binomial(big(n), j) for j in 0:k-1) / big(2)^n
    k = 1
    while 2(k + 1) <= n && 1 - 2below(k + 1) >= 0.95
        k += 1
    end
    return k
end
short(x) = x == 0 ? "0" : 0.01 <= abs(x) < 1000 ? @sprintf("%.2g", x) : @sprintf("%.0e", x)
"Median and its interval from order statistics; one value if all are equal or there is only one."
function interval(v; f = short)
    v = sort!(filter(!isnan, v)); isempty(v) && return "–"
    k = rank_(length(v)); a, m, b = f(v[k]), f(median_(v)), f(v[end+1-k])
    return a == b ? m : "$m [$a, $b]"
end
"A count with Wilson's 95 % interval in per cent."
function rate(k, n)
    z = 1.96; p = k / n; c = (p + z^2 / 2n) / (1 + z^2 / n); w = z / (1 + z^2 / n) * sqrt(p * (1 - p) / n + z^2 / 4n^2)
    return @sprintf("%d/%d [%.0f, %.0f]", k, n, 100max(c - w, 0), 100min(c + w, 1))
end
milli(x) = short(1000x)
"The largest, since the first run of a structure pays; empty below 1 ms."
slowest(v) = (v = filter(!isnan, v); isempty(v) || maximum(v) < 1e-3 ? "–" : milli(maximum(v)))
overconfident(r) = (r[:claim] == "exact" && r[:verdict] != "exact") || (r[:claim] == "converged" && r[:verdict] == "wrong")

"Markdown tables: an overview by family and method, and one line per case and method."
function summarise(path)
    rows = read_rows(path); io = IOBuffer()
    families = unique(r[:family] for r in rows)
    println(io, "## Outcomes\n\nVerdicts are counts of runs; false confidence is a claim that the errors contradict, with Wilson's 95 % interval in per cent.\n")
    println(io, "| family | method | runs | exact | close | wrong | right refusal | needless refusal | not converged | error | skipped | false confidence |\n|", "---|"^12)
    for f in families, m in unique(r[:method] for r in rows if r[:family] == f)
        R = [r for r in rows if r[:family] == f && r[:method] == m]; c(k, v) = count(r -> r[k] == v, R); ran = length(R) - c(:status, "skipped")
        println(io, "| ", join((f, "`$m`", length(R), c(:verdict, "exact"), c(:verdict, "close"), c(:verdict, "wrong"), c(:verdict, "right"), c(:verdict, "needless"),
                                c(:status, "not_converged"), c(:status, "error"), c(:status, "skipped"), rate(count(overconfident, R), max(ran, 1))), " | "), " |")
    end
    println(io, "\nA run that did not converge is counted under its verdict as well.\n")
    for f in families
        R = [r for r in rows if r[:family] == f]
        measures = [k for k in (:err_mean, :err_sd, :err_logz, :err_prob, :err_logodds, :err_abs) if any(r -> !isempty(r[k]), R)]
        println(io, "## ", f, "\n\n| case | method | ok | ", join(replace.(String.(measures), "err_" => ""), " | "), " | sweeps | ms | compile ms | MB allocated |\n|", "---|"^(7 + length(measures)))
        for c in unique(r[:case] for r in R), m in unique(r[:method] for r in R if r[:case] == c)
            G = [r for r in R if r[:case] == c && r[:method] == m]; col(k; kw...) = interval([number(r, k) for r in G]; kw...)
            println(io, "| ", join((c, "`$m`", "$(count(r -> r[:status] == "ok", G))/$(length(G))", (col(k) for k in measures)..., col(:sweeps; f = x -> string(round(Int, x))),
                                    col(:time_s; f = milli), slowest([number(r, :compile_s) for r in G]), col(:alloc_bytes; f = x -> short(x / 1e6))), " | "), " |")
        end
        println(io)
    end
    reasons = unique((r[:family], r[:method], r[:status], replace(r[:detail], r"\d+(\.\d+)?(e-?\d+)?" => "#")) for r in rows if r[:status] in ("refused", "error", "skipped", "not_converged") || occursin("warned", r[:detail]))
    println(io, "## Reasons of refusals, errors, skips and warnings\n\nNumbers replaced by `#`.\n")
    foreach(((f, m, s, d),) -> println(io, "- ", f, ", `", m, "`, ", s, ": ", d), reasons)
    return String(take!(io))
end

abspath(PROGRAM_FILE) == (@__FILE__) && print(summarise(only(ARGS)))
