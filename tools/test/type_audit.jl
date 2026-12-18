using Test
include(joinpath(@__DIR__, "..", "type_audit.jl"))

module Fixtures
struct Holder
    fn::Base.Fix1{typeof(+),Any}
end
function probe(@nospecialize(x))
    return () -> x, () -> x
end
# Julia 1.12 parameterizes these real closures on the captured type even with
# @nospecialize. Exercise erased collisions on that version with explicit types.
if fieldtype(typeof(first(probe(1))), 1) !== Any
    struct var"#probe#1"
        x::Any
    end
    struct var"#probe#2"
        x::Any
    end
end
struct var"#1#2"
    x::Any
end
module Nested
struct Bad
    value::Any
end
end
end

@testset "Type audit" begin
    rows = audit(Fixtures)
    @test haskey(rows, "Holder.fn")
    @test haskey(rows, "Nested.Bad.value")
    @test count(startswith("closure probe"), keys(rows)) == 2
    @test haskey(rows, "closure probe.x [1]")
    @test haskey(rows, "closure anonymous.x")
    # counters compare as numbers, so `#f#9` is numbered before `#f#10`
    @test sort([Symbol("#f#10"), Symbol("#f#9")]; by = counter_order) == [Symbol("#f#9"), Symbol("#f#10")]
end
