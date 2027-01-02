# The tables and the criteria of `bench/sparse_solves.md` from the raw rows. Times, bytes, iterations and
# entries are those of the first seed, the only one timed; errors, residuals and claims are the worst over all seeds.

function read_rows(dir)
    files = sort(filter(f -> startswith(f, "rows_") && endswith(f, ".tsv"), readdir(dir)))
    return reduce(vcat, read_file.(joinpath.(dir, files)))
end
function read_file(path)
    lines = split.(readlines(path), '\t')
    names = Symbol.(lines[1])
    value(c) = c == "true" ? true : c == "false" ? false : something(tryparse(Int, c), tryparse(Float64, c), String(c))
    return [NamedTuple{Tuple(names)}(Tuple(value.(l))) for l in lines[2:end]]
end
_unique(f, rows) = unique(map(f, rows))
geomean(v) = exp(mean(log.(v)))

const WRONG = 1e-6
wrong(r) = !(r.err_x <= WRONG && r.err_grad <= WRONG)

function summary_tables(dir)
    rows = sort(read_rows(dir); by = r -> r.seed)
    methods = _unique(r -> r.method, rows)
    full(r) = r.family != "rank loss"
    for p in _unique(r -> (r.family, r.param), rows)
        here = filter(r -> (r.family, r.param) == p, rows)
        r1 = first(here)
        println("\n**$(p[1]) $(p[2])** (n = $(r1.n), m = $(r1.m), reference: $(r1.reference))\n")
        println("| method | claims | iterations | stored | fresh ms | reused ms | fresh kB | reused kB | residual x | residual w | error x | error gradient | reused against fresh |")
        println("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for m in methods
            c = filter(r -> r.method == m, here)
            isempty(c) && continue
            mid(f) = f(first(c)); top(f) = maximum(map(f, c))
            claims = count(r -> r.claims, c) == length(c) ? "yes" : any(r -> r.claims, c) ? "some" : "no"
            any(r -> r.claims && wrong(r), c) && (claims *= ", **wrong**")
            stored = mid(r -> r.stored)
            @printf("| %s | %s | %d | %s | %.3f | %.3f | %.1f | %.1f | %.0e | %.0e | %.0e | %.0e | %.0e |\n", m, claims, mid(r -> r.iterations),
                    stored < 0 ? "–" : string(round(Int, stored)), mid(r -> r.fresh_ms), mid(r -> r.reused_ms), mid(r -> r.fresh_bytes) / 1e3,
                    mid(r -> r.reused_bytes) / 1e3, top(r -> r.res_x), top(r -> r.res_w), top(r -> r.err_x), top(r -> r.err_grad), top(r -> r.reuse_diff))
        end
    end

    println("\n**Criterion B and C.** Reused time against the fastest admissible method, over the full-rank problems\n")
    silent(m) = filter(r -> r.method == m && r.claims && wrong(r), rows)
    admissible = filter(m -> isempty(silent(m)), methods)
    ids = _unique(r -> (r.family, r.param, r.seed), filter(r -> full(r) && r.seed == 1, rows))
    at = Dict((r.family, r.param, r.seed, r.method) => r for r in rows)
    best = Dict(p => minimum(at[(p..., m)].reused_ms for m in admissible if haskey(at, (p..., m)) && at[(p..., m)].claims && !wrong(at[(p..., m)]); init = Inf) for p in ids)
    println("| method | silently wrong | full-rank rows failed | worst ratio | mean ratio | fresh/reused time | fresh/reused bytes | largest reuse difference |")
    println("|---|---:|---:|---:|---:|---:|---:|---:|")
    for m in methods
        r = [(at[(p..., m)], best[p]) for p in ids if haskey(at, (p..., m))]
        good = filter(((q, _),) -> q.claims && !wrong(q), r)
        ratio = [q.reused_ms / b for (q, b) in good]
        isempty(ratio) && (println("| $m | $(length(silent(m))) | $(length(r)) of $(length(r)) | – | – | – | – | – |"); continue)
        @printf("| %s | %d | %d of %d | %.1f | %.1f | %.2f | %.3g | %.0e |\n", m, length(silent(m)), length(r) - length(good), length(r),
                maximum(ratio), geomean(ratio), geomean([q.fresh_ms / q.reused_ms for (q, _) in good]),
                geomean([q.fresh_bytes / max(q.reused_bytes, 1) for (q, _) in good]), maximum(q.reuse_diff for (q, _) in good))
    end
    for m in methods, r in silent(m)
        @printf("- silently wrong: %s on %s %s, seed %d: error x %.0e, gradient %.0e\n", m, r.family, r.param, r.seed, r.err_x, r.err_grad)
    end

    println("\n**Criterion A.** KrylovJL against in-house, the same method, reused\n")
    println("| method | pairs | only in-house converged | only KrylovJL converged | time ratio, mean | smallest | largest (in-house above 0.1 ms) | bytes in-house | bytes KrylovJL | gradient error worse than allowed |")
    println("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m in ("MINRES", "GMRES + BJ")
        pairs = [(r, at2) for r in rows if r.seed == 1 && r.method == m for at2 in rows if at2.method == "KrylovJL " * m &&
                 (at2.family, at2.param, at2.seed) == (r.family, r.param, r.seed)]
        both = filter(((a, b),) -> a.claims && b.claims, pairs)
        ratio = [b.reused_ms / a.reused_ms for (a, b) in both]
        slow = [b.reused_ms / a.reused_ms for (a, b) in both if a.reused_ms > 0.1]
        @printf("| %s | %d | %d | %d | %.2f | %.2f | %.2f | %d | %d | %d |\n", m, length(pairs), count(((a, b),) -> a.claims && !b.claims, pairs),
                count(((a, b),) -> b.claims && !a.claims, pairs), geomean(ratio), minimum(ratio), maximum(slow; init = 0.0),
                maximum(a.reused_bytes for (a, _) in pairs), maximum(b.reused_bytes for (_, b) in pairs),
                count(((a, b),) -> b.err_grad > max(10a.err_grad, 1e-8), both))
    end
end
