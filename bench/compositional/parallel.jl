# The smoke run: groups of families in processes of their own, and their rows in one file. Included by `compositional.jl`.
const PARTS = (["chain", "singular", "clamp"], ["width", "wide", "edits"], ["switching"], ["fixtures"])
let out = output_folder(ARGS), script = joinpath(dirname(@__DIR__), "compositional.jl"), project = dirname(Base.active_project())
    runs = map(PARTS) do part
        log = joinpath(out, join(part, "-") * ".log")
        cmd = ignorestatus(`$(Base.julia_cmd()) -t 1 --project=$project $script $part --out=$out`)
        (; part, log, process = run(pipeline(cmd; stdout = log, stderr = log); wait = false))
    end
    foreach(r -> wait(r.process), runs)
    for r in runs
        success(r.process) || (println(join(last(readlines(r.log), 30), '\n')); error("the families ", join(r.part, ", "), " failed; log: ", r.log))
    end
    files = [joinpath(out, "smoke-" * join(part, "-") * ".tsv") for part in PARTS]
    path = joinpath(out, "smoke.tsv")
    open(path, "w") do io
        for (k, f) in enumerate(files), l in (k == 1 ? readlines(f) : filter(l -> !startswith(l, "#"), readlines(f))[2:end])
            println(io, l)
        end
    end
    foreach(rm, files); foreach(f -> rm(replace(f, ".tsv" => ".md")), files)
    table = summarise(path); write(joinpath(out, "smoke.md"), table)
    println(table, "\nRows: ", path)
end
