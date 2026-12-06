# ExplicitImports.jl (Q3): no implicit imports, no stale ones, names through their owners, only
# public names from outside the repository. The rules and why sibling packages are exempt from the
# public checks: lib/LenticulumCore.jl/test/support/explicit_imports.jl. An exception is listed
# with its reason, as in aqua.jl.
module ImplicitSolversExplicitImportsCheck

using ImplicitSolvers, Test
include(joinpath(@__DIR__, "..", "..", "LenticulumCore.jl", "test", "support", "explicit_imports.jl"))

@testset "ExplicitImports" begin
    test_package_imports(ImplicitSolvers;
        public_ignore = (
            :BlasInt,          # LinearAlgebra.BlasInt: the integer type of the LAPACK calls; LinearAlgebra declares no public alias
        ))
end

# Q34 (LP-113, INF-H3): Mycelium exports its own `reinit!` and VariationalDiffusion its own `DenseSolve`;
# a name exported by two loaded packages is usable by neither, so ImplicitSolvers exports neither.
@testset "Q34: reinit! and DenseSolve are not exported" begin
    @test !Base.isexported(ImplicitSolvers, :reinit!)
    @test !Base.isexported(ImplicitSolvers, :DenseSolve)
end

end
