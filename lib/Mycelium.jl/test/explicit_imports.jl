# ExplicitImports.jl (Q3): no implicit imports, no stale ones, names through their owners, only
# public names from outside the repository. The rules and why sibling packages are exempt from the
# public checks: lib/LenticulumCore.jl/test/support/explicit_imports.jl. An exception is listed
# with its reason, as in aqua.jl.
module MyceliumExplicitImportsCheck

using Mycelium, Test
include(joinpath(@__DIR__, "..", "..", "LenticulumCore.jl", "test", "support", "explicit_imports.jl"))

@testset "ExplicitImports" begin
    test_package_imports(Mycelium;
        public_ignore = (
            Symbol("@adapt_structure"),   # documented in Adapt's manual, not declared `public` by Adapt 4
            :BlasFloat,        # LinearAlgebra.BlasFloat: the element types BLAS takes, used to dispatch to it; no public alias
            :RefValue,         # Base.RefValue: the concrete type of `Ref(x)`, for a concrete field (Q2); `Ref` is abstract
        ))
end

end
