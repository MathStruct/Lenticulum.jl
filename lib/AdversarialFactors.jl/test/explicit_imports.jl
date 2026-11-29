# ExplicitImports.jl (Q3): no implicit imports, no stale ones, names through their owners, only
# public names from outside the repository. The rules and why sibling packages are exempt from the
# public checks: lib/LenticulumCore.jl/test/support/explicit_imports.jl. An exception is listed
# with its reason, as in aqua.jl.
module AdversarialFactorsExplicitImportsCheck

using AdversarialFactors, Test
include(joinpath(@__DIR__, "..", "..", "LenticulumCore.jl", "test", "support", "explicit_imports.jl"))

@testset "ExplicitImports" begin
    test_package_imports(AdversarialFactors)   # no exceptions
end

end
