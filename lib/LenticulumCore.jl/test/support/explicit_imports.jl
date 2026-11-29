# ExplicitImports.jl beside Aqua (Q3): every package's test/explicit_imports.jl includes this file
# and calls `test_package_imports`.
#
# All seven checks of `test_explicit_imports` run: no implicit imports (`using X` without a name
# list), no stale explicit imports, imports and qualified accesses through the name's owner, no
# self-qualified accesses, and only public names taken from other packages.
#
# The packages of this repository are developed together and reach into each other's internals by
# design (`Mycelium._belief`, `LenticulumCore._chol`, …): they are one code base split along its
# dependency graph, not independent libraries. So the two "public" checks are applied only to
# names taken from modules outside the repository (`from`); a non-public name of Base, a standard
# library or a dependency is a finding, a non-public name of a sibling package is not. Every other
# exception is listed in the package's file with its reason, as `test/aqua.jl` lists Aqua's.

using ExplicitImports: ExplicitImports, test_explicit_imports
using Test: @test, @testset

const REPOSITORY_PACKAGES = (:ImplicitSolvers, :LenticulumCore, :Mycelium, :MyceliumLearning, :Lenticulum,
                             :VariationalDiffusion, :ImplicitLayers, :AlgebraicFactors, :AdversarialFactors)

# the modules loaded in this process that do not belong to the repository; a package extension of a
# sibling (`LenticulumCoreCUDAExt`) belongs to it
_outside_repository(m::Module) =
    !any(p -> nameof(Base.moduleroot(m)) === p || startswith(string(nameof(m)), string(p)), REPOSITORY_PACKAGES)

function _external_modules()
    mods = Module[Base, Core]
    for m in values(Base.loaded_modules)
        _outside_repository(m) && m ∉ mods && push!(mods, m)
    end
    return Tuple(mods)
end

# ExplicitImports also analyses every extension of `pkg` that is loaded in the process (in a suite,
# those whose trigger packages the tests loaded before this check; LP-104 finding 1). The import
# checks apply to them in full. The two public checks do not: an extension exists to implement
# another package's interface for rules and types (ForwardDiff's `Dual`, `partials`, `value`;
# Mooncake's `rrule!!`, `CoDual`; ChainRulesCore's `backing`; Krylov's `warm_start!`), which that
# package documents but does not declare `public`. ExplicitImports refuses an extension in `ignore`
# (it is not a submodule), so the two public checks are run here, on ExplicitImports' own analysis
# (`improper_explicit_imports`, `improper_qualified_accesses`) with the filters of its
# `check_all_explicit_imports_are_public` and `check_all_qualified_accesses_are_public` (1.15:
# `skip = (Base => Core,)`, `from`, names in `ignore`, self-qualified accesses dropped), and the
# extension modules left out.
function _loaded_extensions(pkg::Module)
    project = Base.parsed_toml(joinpath(pkgdir(pkg), "Project.toml"))
    names = keys(get(project, "extensions", Dict{String,Any}()))
    return Module[ext for ext in (Base.get_extension(pkg, Symbol(n)) for n in names) if ext !== nothing]
end

_from_outside(m, from) = any(f -> ExplicitImports.has_ancestor(m, f), from)

function _nonpublic_rows(pkg::Module, from, ignore)
    exts = _loaded_extensions(pkg)
    rows = String[]
    for (sub, problematic) in ExplicitImports.improper_explicit_imports(pkg; strict = false)
        any(e -> ExplicitImports.has_ancestor(sub, e), exts) && continue
        for r in problematic
            (r.name in ignore || r.public_import) && continue
            r.importing_from === Base && ExplicitImports.public_or_exported(Core, r.name) && continue
            _from_outside(r.importing_from, from) || continue
            push!(rows, "using $(r.importing_from): $(r.name) # not public, at $(r.location)")
        end
    end
    for (sub, problematic) in ExplicitImports.improper_qualified_accesses(pkg)
        any(e -> ExplicitImports.has_ancestor(sub, e), exts) && continue
        for r in problematic
            (r.name in ignore || r.public_access || r.self_qualified) && continue
            r.accessing_from === Base && ExplicitImports.public_or_exported(Core, r.name) && continue
            _from_outside(r.accessing_from, from) || continue
            push!(rows, "$(r.accessing_from).$(r.name) # not public, at $(r.location)")
        end
    end
    return rows
end

"""
    test_package_imports(pkg; ignore = (), public_ignore = (), owner_ignore = ())

Runs ExplicitImports' checks on `pkg` and its loaded extensions. `ignore` names exceptions for every
check; `public_ignore` names that may be taken from an outside module although it does not declare
them public; `owner_ignore` names that may be reached through a module other than their owner (each
with its reason at the call).
"""
function test_package_imports(pkg::Module; ignore::Tuple = (), public_ignore::Tuple = (), owner_ignore::Tuple = ())
    test_explicit_imports(pkg;
        ignore,
        all_explicit_imports_via_owners = (; ignore = owner_ignore),
        all_qualified_accesses_via_owners = (; ignore = owner_ignore),
        all_explicit_imports_are_public = false,
        all_qualified_accesses_are_public = false)
    @testset "only public names from outside the repository" begin
        @test isempty(_nonpublic_rows(pkg, _external_modules(), (ignore..., public_ignore...)))
    end
end
