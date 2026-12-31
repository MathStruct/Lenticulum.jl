# Q63: the shared check model (`src/checks.jl`). A property nobody checked stays `:unknown`, and
# none of the queries turns a missing check into a passed one.
using Test, LenticulumCore
using LenticulumCore: _CHECK_STATUSES, _normalize_check_tolerance, _show_check_line
import ForwardDiff

@testset "Q63: PropertyCheck and its queries" begin
    @testset "construction, statuses and tolerances" begin
        c = PropertyCheck(:converged, :verified, :implicit_infer, 1e-9, :solver_residual, "a", "b")
        @test c.property === :converged && c.status === :verified && c.method === :implicit_infer
        @test c.tolerance === 1e-9 && c.evidence === :solver_residual
        @test c.assumptions == "a" && c.reason == "b"
        @test c.assumptions isa String && c.reason isa String
        # the keyword form and its defaults
        k = PropertyCheck(:x, :unknown)
        @test k.method === :none && k.tolerance === nothing && k.evidence === :none
        @test k.assumptions == "" && k.reason == ""
        @test PropertyCheck(:converged, :verified; method = :implicit_infer, tolerance = 1e-9,
                            evidence = :solver_residual, assumptions = "a", reason = "b") == c
        # every status is accepted; anything else throws
        for s in _CHECK_STATUSES
            @test PropertyCheck(:p, s).status === s
        end
        @test_throws ArgumentError PropertyCheck(:p, :ok)
        @test_throws ArgumentError PropertyCheck(:p, :Verified)
        @test_throws ArgumentError PropertyCheck(:p, :ok, :m, nothing, :e, "", "")
        # tolerances: nothing, a real number (any type, as Float64), or (atol, rtol)
        @test PropertyCheck(:p, :verified; tolerance = 1f-3).tolerance === Float64(1f-3)
        @test PropertyCheck(:p, :verified; tolerance = 2).tolerance === 2.0
        @test PropertyCheck(:p, :verified; tolerance = 1 // 4).tolerance === 0.25
        nt = PropertyCheck(:p, :verified; tolerance = (atol = 1f-8, rtol = 1)).tolerance
        @test nt === (atol = Float64(1f-8), rtol = 1.0)
        @test_throws ArgumentError PropertyCheck(:p, :verified; tolerance = "1e-3")
        @test_throws ArgumentError PropertyCheck(:p, :verified; tolerance = (1e-3, 1e-2))
        @test_throws ArgumentError PropertyCheck(:p, :verified; tolerance = (rtol = 1e-3, atol = 1e-2))
        @test_throws ArgumentError PropertyCheck(:p, :verified; tolerance = (atol = "x", rtol = 0))
        @test_throws ArgumentError PropertyCheck(:p, :verified; tolerance = (atol = 1 + 0im, rtol = 0))
        @test_throws ArgumentError _normalize_check_tolerance([1e-3])
        # dual numbers, nested too, are stored as their primal value
        d = ForwardDiff.Dual(0.5, 1.0)
        @test PropertyCheck(:p, :verified; tolerance = d).tolerance === 0.5
        dd = ForwardDiff.Dual{:outer}(ForwardDiff.Dual{:inner}(0.25, 1.0), ForwardDiff.Dual{:inner}(1.0, 0.0))
        @test PropertyCheck(:p, :verified; tolerance = dd).tolerance === 0.25
        @test PropertyCheck(:p, :verified; tolerance = (atol = d, rtol = dd)).tolerance === (atol = 0.5, rtol = 0.25)
        # the field type is a small concrete union and a vector of checks is concrete
        @test isconcretetype(eltype(PropertyCheck[c, k]))
        @test all(isconcretetype, Base.uniontypes(fieldtype(PropertyCheck, :tolerance)))
    end

    @testset "equality and hashing" begin
        a = PropertyCheck(:p, :verified; tolerance = (atol = 1e-8, rtol = 1e-6), reason = "r")
        b = PropertyCheck(:p, :verified; tolerance = (atol = 1e-8, rtol = 1e-6), reason = "r")
        @test a == b && isequal(a, b) && hash(a) == hash(b)
        @test length(Set([a, b])) == 1
        for other in (PropertyCheck(:q, :verified; tolerance = (atol = 1e-8, rtol = 1e-6), reason = "r"),
                      PropertyCheck(:p, :violated; tolerance = (atol = 1e-8, rtol = 1e-6), reason = "r"),
                      PropertyCheck(:p, :verified; tolerance = 1e-8, reason = "r"),
                      PropertyCheck(:p, :verified; tolerance = (atol = 1e-8, rtol = 1e-6), reason = "s"),
                      PropertyCheck(:p, :verified; tolerance = (atol = 1e-8, rtol = 1e-6), reason = "r", assumptions = "x"),
                      PropertyCheck(:p, :verified; method = :m, tolerance = (atol = 1e-8, rtol = 1e-6), reason = "r"),
                      PropertyCheck(:p, :verified; evidence = :e, tolerance = (atol = 1e-8, rtol = 1e-6), reason = "r"))
            @test a != other
        end
        # NaN tolerances compare by isequal, consistently with the hash
        n1, n2 = PropertyCheck(:p, :unknown; tolerance = NaN), PropertyCheck(:p, :unknown; tolerance = NaN)
        @test n1 == n2 && hash(n1) == hash(n2)
        @test PropertyCheck(:p, :unknown; tolerance = 0.0) != PropertyCheck(:p, :unknown; tolerance = -0.0)
    end

    @testset "queries: a missing check stays unknown" begin
        cs = [PropertyCheck(:a, :verified), PropertyCheck(:b, :inapplicable), PropertyCheck(:c, :unknown),
              PropertyCheck(:d, :violated), PropertyCheck(:a, :violated)]
        @test property_checks(cs) === cs
        @test property_check(cs, :a) === cs[1]                  # the first check of a property
        @test property_check(cs, :zz) === nothing
        @test property_status(cs, :a) === :violated             # duplicate :a combines conservatively (:violated > :verified)
        @test property_status([PropertyCheck(:a, :verified), PropertyCheck(:a, :unknown)], :a) === :unknown
        @test property_status([PropertyCheck(:a, :inapplicable), PropertyCheck(:a, :verified)], :a) === :verified
        @test !all_verified([PropertyCheck(:a, :verified), PropertyCheck(:a, :violated)], :a)
        @test property_status(cs, :b) === :inapplicable
        @test property_status(cs, :c) === :unknown
        @test property_status(cs, :d) === :violated
        @test property_status(cs, :zz) === :unknown              # never checked
        @test properties_with_status(cs, :verified) == [:a]
        @test properties_with_status(cs, :violated) == [:d, :a]
        @test properties_with_status(cs, :unknown) == [:c]       # :zz is not listed: it has no check
        @test properties_with_status(cs, :inapplicable) == [:b]
        @test properties_with_status(PropertyCheck[], :verified) == Symbol[]
        @test properties_with_status(cs, :verified) isa Vector{Symbol}
        @test_throws ArgumentError properties_with_status(cs, :ok)
        @test has_violations(cs)
        @test !has_violations(cs[1:3])
        @test !has_violations(PropertyCheck[])
    end

    @testset "all_verified" begin
        v, i, u, x = PropertyCheck(:v, :verified), PropertyCheck(:i, :inapplicable),
                     PropertyCheck(:u, :unknown), PropertyCheck(:x, :violated)
        @test !all_verified(PropertyCheck[])                     # nothing checked
        @test !all_verified([i])                                 # nothing verified
        @test !all_verified([i, i])
        @test all_verified([v])
        @test all_verified([v, i])
        @test all_verified([i, v, i])
        @test !all_verified([v, u])                              # an unknown check
        @test !all_verified([v, x])                              # a violated check
        @test !all_verified([v, i, u, x])
        # by property: a missing property is unknown, so false
        cs = [v, i, u, x]
        @test all_verified(cs, (:v,))
        @test all_verified(cs, [:v])
        @test all_verified(cs, :v)
        @test !all_verified(cs, ())                               # empty selection verifies nothing
        @test !all_verified(PropertyCheck[], ())
        @test_throws ArgumentError all_verified(cs, (:v, "bad"))
        @test_throws ArgumentError all_verified(cs, (:u, 123))    # validated even if earlier check fails
        @test !all_verified(cs, (:v, :i))
        @test all_verified(cs, (:v, :i); allow_inapplicable = true)
        @test all_verified(cs, :i; allow_inapplicable = true)
        @test !all_verified(cs, (:v, :u); allow_inapplicable = true)
        @test !all_verified(cs, (:v, :x); allow_inapplicable = true)
        @test !all_verified(cs, (:v, :missing); allow_inapplicable = true)
        @test !all_verified(cs, Symbol[:missing])
        # Single-pass stateful iterators must not be exhausted before checking
        @test !all_verified(cs, Iterators.Stateful([:x]))
        @test all_verified(cs, Iterators.Stateful([:v]))
        @test_throws ArgumentError all_verified(cs, Iterators.Stateful(Any[:x, "bad"]))
    end

    @testset "display" begin
        c = PropertyCheck(:round_trip, :verified; method = :round_trip, tolerance = 0.05,
                          evidence = :reversed_query, assumptions = "data units", reason = "distance 0.01")
        s = sprint(show, c)
        @test occursin("PropertyCheck(:round_trip, :verified", s) && occursin("tolerance = 0.05", s)
        @test occursin("evidence = :reversed_query", s)
        p = sprint(show, MIME"text/plain"(), c)
        @test occursin("round_trip: verified", p) && occursin("distance 0.01", p) && occursin("data units", p)
        r = sprint(show, PropertyCheck(:fp, :verified; tolerance = (atol = 1e-8, rtol = 1e-6)))
        @test occursin("(atol = 1.0e-8, rtol = 1.0e-6)", r)
        l = sprint(io -> _show_check_line(io, PropertyCheck(:u, :unknown)))
        @test l == "  u: unknown (none, evidence none)"
    end
end
