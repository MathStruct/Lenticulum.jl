module Adversarial
using LinearAlgebra, Random
export cases, evaluate, reference, report, controls

# Input and expected answer stay separate. Adapters only see the id, input and RNG.
fixture(id, input, labels, expected; atol=1e-8) =
    (; id, input, labels, expected=Float64.(expected), atol)

include("symmetry.jl")

function cases()
    S = [1 .5 .25; .5 1 .5; .25 .5 1]
    J = inv(S)
    J[1,3] = J[3,1] = .01
    [
        fixture(:RQ001, (x=[0.,1.,2.],), (:curvature0,:curvature1,:curvature2,:energy2), [4,0,6,4.5]),
        fixture(:RQ002, (h=.02, grid=range(0,1,length=101)), (:null_error,:inverse_error), [0,0]),
        fixture(:RQ003, (theta=1., noise=[-1.,1.]), (:gradient,:constant_gradient), [1,0]),
        fixture(:RQ004, (; J), (:exact_gain,:bethe_gain), [0.0000281257910453,-0.00246900381057]),
        fixture(:RQ005, (cov=[1 .5; .5 1],), (:fisher,), [4/3]),
        fixture(:RQ006, (precision=4I-ones(3,3), field=[1.,0.,0.]), (:mean1,:variance1), [.5,.5]),
        fixture(:RQ007, (losses=[(0,0),(1,1)], other=[(0,1),(1,0)]), (:same,:opposite), [2,1]),
        fixture(:RQ008, (offset=.5, points=[0.,.5]), (:energy_delta,), [.125-log(cosh(.25))]),
        fixture(:switches, (signs=[-1.,1.],), (:free_agree,:clamped_agree), [1/(1+exp(-1)),.5]),
        fixture(:RQ009, (widths=[1.,3.],), (:wide_mass,:wide_at_zero,:variance1,:variance2), [.75,.5,1,9]),
        fixture(:T1, (starts=[.2,.7,-.2,-.7],), (:lower,:upper), [-1,1]),
        fixture(:T2, (widths=[.08,.04],), (:radius1,:radius2), [1-.08^2/2,1-.04^2/2]; atol=5e-5),
        fixture(:T3, (x=[.01,0.,-.01],), (:positive,:zero,:negative,:derivative_at_fold), [2,1,0,0]),
        fixture(:T4, (x=2.,), (:feasible,:closest_y,:distance), [0,0,1]),
        fixture(:T5, (train_angles=range(0,π,length=17), query=-π/2), (:supported,), [0]),
        fixture(:T6, (field=(x,y)->(-y,x),), (:circulation,), [2]),
        fixture(:T7, (b=2.,), (:positive_sensitivity,:negative_sensitivity), [0,-1]),
        fixture(:T8, (weights=[(1.,4.),(10.,40.),(4.,1.)],), (:base,:scaled,:reversed), [.8,.8,.2]),
        fixture(:T9, (strings=["aaa","bbb"], mask=2), (:agreement,), [1]),
        fixture(:T10, (prior=[.9,.1],), (:posterior1,), [.9]),
        fixture(:T11, (map=x->1-x, start=0., steps=20), (:fixed_point,), [.5]),
        fixture(:labels, (pairs=[(0,1),(1,0)],), (:target_given_zero,), [1]),
        fixture(:correlation, (pairs=[("00","11"),("01","10")],), (:equal1,:equal2), [1,0]),
        fixture(:duplicate, (accuracy=.9, ids=[(1,1),(1,2)]), (:repeated,:independent), [.9,81/82]),
        fixture(:deletion, (first=1, edits=[:query,:insert,:remove]), (:before,:during,:after), [.5,1,.5]),
        fixture(:impossible, (clamps=(0,1),), (:evidence_mass,), [0]),
        fixture(:copy, (sources=[("a...a","b...b"),("a...b","b...a")], prefix="a..."),
                (:last_a1,:last_a2), [1,0]),
        fixture(:bridge, (A=[.9 .1; .2 .8], B=[.1 .1 .8; .8 .1 .1; .1 .8 .1],
                          counts=[2398 1180 1222; 842 1850 2508]),
                (:forward1,:forward2,:forward3,:reverse1,:reverse2),
                [2398/4800,1180/4800,1222/4800,2398/3240,842/3240]),
        fixture(:ring, (x=.3, width=.05, n=128), (:lower,:upper), [-sqrt(.91),sqrt(.91)]; atol=.04),
        symmetry_cases()...
    ]
end

include("reference.jl")

"""Call adapter(id, input, rng) for each fixture. Return nothing for unsupported cases."""
function evaluate(adapter; suite=cases(), seed=42)
    map(suite) do c
        # The seed for each case is independent of filtering and execution order.
        rng = Xoshiro(foldl((s,b)->31s+Int(b), codeunits(String(c.id)); init=seed))
        base = (; c.id, c.labels, c.expected, c.atol, seed)
        try
            raw = adapter(c.id, deepcopy(c.input), rng)
            isnothing(raw) && return (; base..., status=:skip, actual=Float64[], error=missing, detail="")
            raw isa AbstractVector{<:Real} || error("expected a vector of real measurements")
            actual = collect(Float64, raw)
            if length(actual) != length(c.expected)
                if c.id in (:ring,:T1) && all(isfinite,actual)
                    return (; base..., status=:miss, actual, error=Inf, detail="wrong branch count")
                end
                error("wrong number of measurements")
            end
            all(isfinite, actual) || error("non-finite output")
            err = maximum(abs.(actual .- c.expected))
            (; base..., status=err <= c.atol ? :pass : :miss, actual, error=err, detail="")
        catch e
            e isa InterruptException && rethrow()
            (; base..., status=:error, actual=Float64[], error=missing, detail=sprint(showerror,e))
        end
    end
end

function report(io, name, rows)
    for r in rows
        r.status == :skip && continue
        println(io, join((name,r.id,r.status,r.seed,join(r.labels,","),join(r.actual,","),
                          join(r.expected,","),r.error,r.atol,replace(r.detail,r"[\t\r\n]"=>" ")), '\t'))
    end
    println(stderr, name, " ", join(("$s=$(count(r->r.status==s,rows))" for s in (:pass,:miss,:error,:skip)), " "))
end
end
