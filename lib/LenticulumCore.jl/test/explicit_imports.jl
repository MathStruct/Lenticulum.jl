# ExplicitImports.jl (Q3): no implicit imports, no stale ones, names through their owners, only
# public names from outside the repository. The rules and why sibling packages are exempt from the
# public checks: lib/LenticulumCore.jl/test/support/explicit_imports.jl. An exception is listed
# with its reason, as in aqua.jl.
module LenticulumCoreExplicitImportsCheck

using LenticulumCore, Test
include(joinpath(@__DIR__, "support", "explicit_imports.jl"))

@testset "ExplicitImports" begin
    test_package_imports(LenticulumCore;
        public_ignore = (
            :ReshapedArray,                 # `reshape` can return this wrapper, which needs parent-based storage discovery
            :ReinterpretArray,              # `reinterpret` can return this wrapper, which needs parent-based storage discovery
            Symbol("@adapt_structure"),   # documented in Adapt's manual, not declared `public` by Adapt 4
        ),
        owner_ignore = (
            :ADTypes,   # `DI.ADTypes` in the DifferentiationInterface extension: DI is its only trigger, so it cannot load ADTypes itself
        ))
end

end
