using Pkg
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

function _write_pkg(dir, name, uuid; deps = Pair{String,String}[], weakdeps = Pair{String,String}[],
                    extensions = Pair{String,Any}[], body = "", ext_files = Pair{String,String}[])
    mkpath(joinpath(dir, "src"))
    open(joinpath(dir, "Project.toml"), "w") do io
        println(io, "name = \"", name, "\"")
        println(io, "uuid = \"", uuid, "\"")
        println(io, "version = \"0.1.0\"")
        if !isempty(deps)
            println(io, "\n[deps]")
            for (k, v) in deps
                println(io, k, " = \"", v, "\"")
            end
        end
        if !isempty(weakdeps)
            println(io, "\n[weakdeps]")
            for (k, v) in weakdeps
                println(io, k, " = \"", v, "\"")
            end
        end
        if !isempty(extensions)
            println(io, "\n[extensions]")
            for (k, v) in extensions
                if v isa AbstractString
                    println(io, k, " = \"", v, "\"")
                else
                    println(io, k, " = [", join(["\"$t\"" for t in v], ", "), "]")
                end
            end
        end
    end
    write(joinpath(dir, "src", "$name.jl"), "module $name\n$body\nend\n")
    if !isempty(ext_files)
        mkpath(joinpath(dir, "ext"))
        for (fname, content) in ext_files
            write(joinpath(dir, "ext", fname), content)
        end
    end
    return dir
end

function _run_audit(env, args...)
    script = joinpath(@__DIR__, "..", "type_audit.jl")
    cmd = Cmd(`$(Base.julia_cmd()) --startup-file=no --project=$env $script $(collect(args))`; ignorestatus = true)
    out = Pipe()
    err = Pipe()
    proc = run(pipeline(cmd; stdout = out, stderr = err))
    close(out.in); close(err.in)
    return proc.exitcode, read(out, String), read(err, String)
end

@testset "Type audit" begin
    @testset "Reflection and closure numbering" begin
        rows = audit(Fixtures)
        @test haskey(rows, "Holder.fn")
        @test haskey(rows, "Nested.Bad.value")
        @test count(startswith("closure probe"), keys(rows)) == 2
        @test haskey(rows, "closure probe.x [1]")
        @test haskey(rows, "closure anonymous.x")
        # counters compare as numbers, so `#f#9` is numbered before `#f#10`
        @test sort([Symbol("#f#10"), Symbol("#f#9")]; by = counter_order) == [Symbol("#f#9"), Symbol("#f#10")]
    end

    @testset "CLI argument parsing" begin
        o = parse_args(["Mycelium"])
        @test o.pkg === :Mycelium
        @test !o.check && !o.require_all_extensions
        @test isempty(o.allow_skip) && isempty(o.require_extensions)

        o = parse_args(["--check", "--require-all-extensions", "--allow-skip", "ExtA",
                        "--allow-skip=ExtA", "--allow-skip=ExtB",
                        "--require-extension", "ExtC", "--require-extension=ExtD", "LenticulumCore"])
        @test o.pkg === :LenticulumCore
        @test o.check && o.require_all_extensions
        @test o.allow_skip == ["ExtA", "ExtB"]
        @test o.require_extensions == ["ExtC", "ExtD"]

        @test_throws ErrorException parse_args(String[])
        @test_throws ErrorException parse_args(["A", "B"])
        @test_throws ErrorException parse_args(["--unknown", "A"])
        @test_throws ErrorException parse_args(["--require-all-extensions", "--allow-skip"])
        @test_throws ErrorException parse_args(["--require-all-extensions", "--allow-skip", "--check", "A"])
        @test_throws ErrorException parse_args(["--require-all-extensions", "--allow-skip=", "A"])
        @test_throws ErrorException parse_args(["--require-extension", "A"])
        @test_throws ErrorException parse_args(["--require-extension=", "A"])
        @test_throws ErrorException parse_args(["--allow-skip", "ExtA", "A"])
        @test_throws ErrorException parse_args(["--require-all-extensions", "--allow-skip", "ExtA",
                                                "--require-extension", "ExtA", "A"])
    end

    @testset "Exception and extension gating" begin
        exts = Dict("ExtA" => "TrigA", "ExtB" => ["TrigB", "TrigC"])
        @test validate_extension_options(:Pkg, exts, ["ExtA"], ["ExtB"]) === nothing
        @test_throws ErrorException validate_extension_options(:Pkg, exts, ["Typo"], String[])
        @test_throws ErrorException validate_extension_options(:Pkg, exts, String[], ["Typo"])

        table = Dict(
            "MainType.x" => "reason",
            "ExtA.Cache.program" => "reason",
            "ExtAFake.Cache.program" => "reason",
            "ExtB.Old.y" => "reason",
        )
        # ExtA is skipped so ExtA.* is not stale, while ExtAFake.* (prefix collision) and ExtB.* (audited) are stale.
        r = evaluate_check(["MainType.x"], table, ["ExtA"])
        @test !r.ok
        @test isempty(r.missing_reason)
        @test r.stale == ["ExtAFake.Cache.program", "ExtB.Old.y"]

        # Exact match with skipped extension exception passes without strict extension flag.
        table_clean = Dict("MainType.x" => "reason", "ExtA.Cache.program" => "reason")
        r_ok = evaluate_check(["MainType.x"], table_clean, ["ExtA"])
        @test r_ok.ok

        # Missing exception fails.
        r_miss = evaluate_check(["MainType.x", "NewType.z"], table_clean, ["ExtA"])
        @test !r_miss.ok && r_miss.missing_reason == ["NewType.z"]

        # --require-all-extensions fails unless the skipped extension is explicitly allowed.
        r_req_all = evaluate_check(["MainType.x"], table_clean, ["ExtA"]; require_all_extensions = true)
        @test !r_req_all.ok && r_req_all.disallowed_skipped == ["ExtA"]

        r_allowed = evaluate_check(["MainType.x"], table_clean, ["ExtA"];
                                   require_all_extensions = true, allow_skip = ["ExtA"])
        @test r_allowed.ok

        # --require-extension fails if skipped, passes if audited.
        r_req_skip = evaluate_check(["MainType.x"], table_clean, ["ExtA"]; require_extensions = ["ExtA"])
        @test !r_req_skip.ok && r_req_skip.missing_required == ["ExtA"]

        r_req_loaded = evaluate_check(["MainType.x", "ExtA.Cache.program"], table_clean, String[];
                                      require_extensions = ["ExtA"])
        @test r_req_loaded.ok
    end

    @testset "Trigger resolution (UUID isolation and stdlibs)" begin
        test_uuid = "8dfed614-e22c-5e08-85e1-65c5234f0b40"
        bogus_uuid = "99999999-9999-9999-9999-999999999999"
        # Exact UUID finds an already-loaded stdlib.
        pid = trigger_pkgid("Test", Dict("Test" => test_uuid))
        @test pid == Base.PkgId(Base.UUID(test_uuid), "Test")
        # Declared UUID that is absent must NOT substitute a same-named package with a different UUID.
        @test trigger_pkgid("Test", Dict("Test" => bogus_uuid)) === nothing
        # Name fallback applies only when no UUID was declared.
        @test trigger_pkgid("Test", Dict{String,String}()) == Base.PkgId(Base.UUID(test_uuid), "Test")
    end

    @testset "Indirect extension trigger loading (end-to-end)" begin
        mktempdir() do tmp
            u_trig = "11111111-1111-1111-1111-111111111111"
            u_absent = "22222222-2222-2222-2222-222222222222"
            u_wrap = "33333333-3333-3333-3333-333333333333"
            u_target = "44444444-4444-4444-4444-444444444444"

            p_trig = _write_pkg(joinpath(tmp, "IndirectTrig"), "IndirectTrig", u_trig)
            p_wrap = _write_pkg(joinpath(tmp, "WrapperPkg"), "WrapperPkg", u_wrap;
                                deps = ["IndirectTrig" => u_trig],
                                body = "using IndirectTrig")
            p_target = _write_pkg(joinpath(tmp, "TargetPkg"), "TargetPkg", u_target;
                                  weakdeps = ["IndirectTrig" => u_trig, "AbsentTrig" => u_absent],
                                  extensions = [
                                      "TargetPkgIndirectTrigExt" => "IndirectTrig",
                                      "TargetPkgAbsentTrigExt" => "AbsentTrig",
                                      "TargetPkgPartialMultiExt" => ["IndirectTrig", "AbsentTrig"],
                                  ],
                                  ext_files = [
                                      "TargetPkgIndirectTrigExt.jl" => """
                                      module TargetPkgIndirectTrigExt
                                      using TargetPkg, IndirectTrig
                                      struct ExtErased
                                          payload::Any
                                      end
                                      end
                                      """,
                                      "TargetPkgAbsentTrigExt.jl" => """
                                      module TargetPkgAbsentTrigExt
                                      using TargetPkg, AbsentTrig
                                      struct NeverLoaded
                                          payload::Any
                                      end
                                      end
                                      """,
                                      "TargetPkgPartialMultiExt.jl" => """
                                      module TargetPkgPartialMultiExt
                                      using TargetPkg, IndirectTrig, AbsentTrig
                                      struct NeverLoadedMulti
                                          payload::Any
                                      end
                                      end
                                      """,
                                  ])

            env = joinpath(tmp, "env")
            mkpath(env)
            # Consumer env depends directly on TargetPkg and WrapperPkg only; IndirectTrig is indirect.
            Pkg.activate(env) do
                Pkg.develop([PackageSpec(path = p_trig), PackageSpec(path = p_wrap), PackageSpec(path = p_target)]; io = devnull)
                Pkg.rm("IndirectTrig"; io = devnull)
            end

            # Sanity check: IndirectTrig is absent from env/Project.toml (truly indirect).
            env_proj = TOML.parsefile(joinpath(env, "Project.toml"))
            @test !haskey(get(env_proj, "deps", Dict()), "IndirectTrig")

            code, out, err = _run_audit(env, "TargetPkg")
            @test code == 0
            @test occursin("Auditing extension TargetPkgIndirectTrigExt", out)
            @test occursin("TargetPkgIndirectTrigExt.ExtErased.payload::Any", out)
            @test occursin("Skipping extension TargetPkgAbsentTrigExt (triggers unavailable: AbsentTrig)", out)
            @test occursin("Skipping extension TargetPkgPartialMultiExt (triggers unavailable: AbsentTrig)", out)

            code2, out2, _ = _run_audit(env, "--require-all-extensions", "TargetPkg")
            @test code2 == 1
            @test occursin("extension skipped but required: TargetPkgAbsentTrigExt", out2)
            @test occursin("extension skipped but required: TargetPkgPartialMultiExt", out2)

            code3, _, _ = _run_audit(env, "--require-all-extensions",
                                     "--allow-skip", "TargetPkgAbsentTrigExt",
                                     "--allow-skip", "TargetPkgPartialMultiExt", "TargetPkg")
            @test code3 == 0

            # Combined --check + strict gating fails on the unlisted erased field in the indirect extension,
            # and without --allow-skip also reports the disallowed skipped extensions.
            code3c, out3c, _ = _run_audit(env, "--check", "--require-all-extensions",
                                          "--allow-skip", "TargetPkgAbsentTrigExt",
                                          "--allow-skip", "TargetPkgPartialMultiExt", "TargetPkg")
            @test code3c == 1
            @test occursin("not concrete and not an exception: TargetPkgIndirectTrigExt.ExtErased.payload::Any", out3c)

            code3d, out3d, _ = _run_audit(env, "--check", "--require-all-extensions", "TargetPkg")
            @test code3d == 1
            @test occursin("not concrete and not an exception: TargetPkgIndirectTrigExt.ExtErased.payload::Any", out3d)
            @test occursin("extension skipped but required: TargetPkgAbsentTrigExt", out3d)
            @test occursin("extension skipped but required: TargetPkgPartialMultiExt", out3d)

            code4, _, _ = _run_audit(env, "--require-extension", "TargetPkgIndirectTrigExt", "TargetPkg")
            @test code4 == 0

            code5, out5, _ = _run_audit(env, "--require-extension", "TargetPkgAbsentTrigExt", "TargetPkg")
            @test code5 == 1
            @test occursin("required extension was not loaded: TargetPkgAbsentTrigExt", out5)

            code6, _, err6 = _run_audit(env, "--require-extension", "NoSuchExt", "TargetPkg")
            @test code6 != 0
            @test occursin("Unknown extension(s)", err6)
        end
    end
end
