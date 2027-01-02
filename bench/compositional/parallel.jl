# A whole run, of either size: groups of families in processes of their own, and their rows in one file. Included by `compositional.jl`.
const PARTS = SMOKE ? (["chain", "singular", "clamp", "f32_chain"], ["width", "wide", "edits", "masks", "f32_grid"], ["switching", "switching_edits", "f32_switching", "sequences"], ["fixtures", "discrete"]) :
                      (["chain", "clamp", "singular", "switching", "fixtures", "f32_switching"], ["width", "wide", "edits", "switching_edits"],
                       ["masks", "sequences"], ["discrete", "f32_chain", "f32_grid"])
let out = output_folder(ARGS), script = joinpath(dirname(@__DIR__), "compositional.jl"), project = dirname(Base.active_project()), size_ = SMOKE ? "smoke" : "full"
    runs = map(PARTS) do part
        log = joinpath(out, join(part, "-") * ".log")
        cmd = ignorestatus(`$(Base.julia_cmd()) $(SMOKE ? ["-O1"] : String[]) -t 1 --project=$project $script $part --out=$out`)      # smoke: less compiling
        (; part, log, process = run(pipeline(cmd; stdout = log, stderr = log); wait = false))
    end
    foreach(r -> wait(r.process), runs)
    for r in runs
        success(r.process) || (println(join(last(readlines(r.log), 30), '\n')); error("the families ", join(r.part, ", "), " failed; log: ", r.log))
    end
    files = [joinpath(out, size_ * "-" * join(part, "-") * ".tsv") for part in PARTS]
    path = joinpath(out, size_ * ".tsv")
    open(path, "w") do io
        for (k, f) in enumerate(files), l in (k == 1 ? readlines(f) : filter(l -> !startswith(l, "#"), readlines(f))[2:end])
            println(io, l)
        end
    end
    foreach(rm, files); foreach(f -> rm(replace(f, ".tsv" => ".md")), files); foreach(r -> rm(r.log), runs)
    table = summarise(path); write(joinpath(out, size_ * ".md"), table)
    println(table, "\nRows: ", path)
end
