# The website: the vault, the API documentation and the tutorials, built by icosahedrite.
#
#   julia --project=docs docs/make.jl      # -> docs/vault-build/
#
# Julia is needed for one thing, to run the tutorials. The pages under docs/src/, written in
# Documenter's syntax, and the docstrings are read by the engine (docs/site/build.sh, which can be
# run alone and then shows the tutorials without their results).
using Literate
using SHA: sha1
using TOML

# --- Tutorials: docs/literate/*.jl → a page and a Jupyter notebook each --------------------
# Each tutorial is executed once by Literate (outputs and plots written into plain Markdown),
# and the result is cached under docs/cache/tutorials, keyed by a hash of the script, the docs
# environment and the source of the Lenticulum packages it loads. An unchanged tutorial is
# copied from the cache instead of re-run, so the slow ones (they train networks) only run
# when they or the code they exercise change. CI keeps docs/cache between runs
# (.github/workflows/Docs.yml). Set LENTICULUM_RERUN_TUTORIALS=1 to ignore the cache.
# The notebook is written unexecuted, for download, and linked from the top of the page.
const ROOT = dirname(@__DIR__)
const LITERATE = joinpath(@__DIR__, "literate")
const TUTORIALS = joinpath(@__DIR__, "src", "tutorials")
const CACHE = joinpath(@__DIR__, "cache", "tutorials")
const PKGDIRS = Dict(name => joinpath(ROOT, "lib", name * ".jl") for name in
                     ("Lenticulum", "LenticulumCore", "Mycelium", "MyceliumLearning", "VariationalDiffusion",
                      "ImplicitLayers", "ImplicitSolvers", "AdversarialFactors", "AlgebraicFactors"))

function sources(dir)
    files = String[]
    for sub in ("src", "ext")
        isdir(joinpath(dir, sub)) || continue
        for (root, _, fs) in walkdir(joinpath(dir, sub)), f in fs
            endswith(f, ".jl") && push!(files, joinpath(root, f))
        end
    end
    return sort(files)
end

# script + docs environment + every Lenticulum package the script loads (and the core two)
function tutorial_key(script)
    src = read(script, String)
    used = Set(["LenticulumCore", "Mycelium"])
    for m in eachmatch(r"^(?:using|import)\s+([^\n]+)"m, src), w in eachmatch(r"\w+", m[1])
        haskey(PKGDIRS, w.match) && push!(used, w.match)
    end
    # and the packages those load, through their `[sources]` (INF-H4, LP-113): a change to
    # MyceliumLearning or ImplicitSolvers changes every tutorial that loads Lenticulum
    todo = collect(used)
    while !isempty(todo)
        deps = get(TOML.parsefile(joinpath(PKGDIRS[pop!(todo)], "Project.toml")), "sources", Dict())
        for d in keys(deps)
            haskey(PKGDIRS, d) && !(d in used) && (push!(used, d); push!(todo, d))
        end
    end
    io = IOBuffer()
    write(io, src, read(joinpath(@__DIR__, "Project.toml")))
    for pkg in sort(collect(used)), f in sources(PKGDIRS[pkg])
        write(io, relpath(f, ROOT), read(f))
    end
    return bytes2hex(sha1(take!(io)))[1:16]
end

# notebooks have no bibliography: [key](@cite) becomes "(key)", and the @bibliography block goes
uncite(s) = replace(replace(s, r"\[([^\]]+)\]\(@cite[tp]?\)" => s"(\1)"),
                    r"^# ```@bibliography\n(?:# .*\n)*?# ```\n"m => "# See the references page of the documentation.\n")

# Literate's plain-Markdown flavour strips Documenter's (@ref) and (@id …) links; protect them
protect(s) = replace(s, "(@" => "(LITERATE-AT-")
restore(s) = replace(s, "(LITERATE-AT-" => "(@")

rm(TUTORIALS; force = true, recursive = true)
mkpath(TUTORIALS)
tutorial_pages = String[]
for file in sort(filter(endswith(".jl"), readdir(LITERATE)))
    name = splitext(file)[1]
    script = joinpath(LITERATE, file)
    badge(content) = replace(content, r"^(# # .*\n)"m =>
        SubstitutionString("\\1#\n#md # [Download as a Jupyter notebook]($(name).ipynb)\n" *
            "#nb # *Setup:* run this in a Julia environment where Lenticulum's packages are\n" *
            "#nb # developed (see the README) and the other packages of the first code cell are added.\n"); count = 1)
    cached = joinpath(CACHE, "$(name)-$(tutorial_key(script))")
    if isdir(cached) && get(ENV, "LENTICULUM_RERUN_TUTORIALS", "0") != "1"
        @info "Tutorial $(name): reusing the cached rendering"
    else
        @info "Tutorial $(name): executing"
        tmp = mktempdir()
        Literate.markdown(script, tmp; flavor = Literate.CommonMarkFlavor(), execute = true,
                          preprocess = protect ∘ badge, postprocess = restore)
        for old in filter(d -> startswith(d, "$(name)-"), isdir(CACHE) ? readdir(CACHE) : String[])
            rm(joinpath(CACHE, old); recursive = true)               # drop stale renderings
        end
        mkpath(dirname(cached))
        mv(tmp, cached; force = true)
    end
    foreach(f -> cp(joinpath(cached, f), joinpath(TUTORIALS, f); force = true), readdir(cached))
    Literate.notebook(script, TUTORIALS; execute = false, preprocess = uncite)
    push!(tutorial_pages, "tutorials/$(name).md")
end

# --- The site --------------------------------------------------------------------------------
# `master` builds mathstruct.org/Lenticulum.jl, the development branch a preview of it under
# preview/, so that a change can be checked on the real site before it is merged. The preview has no
# comment threads, so it does not open discussions that duplicate the real ones. The Docs
# workflow deploys either (docs/site/deploy_vault.sh). Needs Node ≥ 22.18.
const PREVIEW = get(ENV, "GITHUB_REF_NAME", "") == "dev-danielb"   # `refactor` and `dev` build without deploying
withenv("VAULT_BASEURL" => "mathstruct.org/Lenticulum.jl" * (PREVIEW ? "/preview" : ""),
        "VAULT_COMMENTS" => PREVIEW ? "0" : "1") do
    run(`$(joinpath(@__DIR__, "site", "build.sh"))`)
end
