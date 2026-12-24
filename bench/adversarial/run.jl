# Manual entry point. The weekly smoke runner does not recurse into this directory.
include("Adversarial.jl")
using .Adversarial
include("../provenance.jl")

const SMOKE = get(ENV,"LENTICULUM_SMOKE","false") == "true"
const adapters = Dict{String,Function}("reference"=>reference, "controls"=>controls)
if "--families" in ARGS
    include("families.jl")
    merge!(adapters,families)
end

function main(args)
    seed = parse(Int,get(ENV,"ADVERSARIAL_SEED","42"))
    allcases = cases()
    ids = Symbol.(filter(x->x != "--families",args))
    unknown = setdiff(ids,getproperty.(allcases,:id))
    isempty(unknown) || error("Unknown cases: $(join(unknown, ", "))")
    if isempty(ids) && SMOKE
        ids = [:RQ006,:RQ008,:RQ009,:T10,:T11,:ring]
    end
    suite = filter(c->isempty(ids) || c.id in ids,allcases)
    provenance(stderr)
    println("family\tcase\tstatus\tseed\tlabels\tactual\texpected\tmax_abs_error\tatol\tdetail")
    ok = true
    for name in sort(collect(keys(adapters)))
        rows = evaluate(adapters[name]; suite,seed)
        report(stdout,name,rows)
        flush(stdout)
        ok &= all(r->r.status != :error,rows)
        name == "reference" && (ok &= all(r->r.status == :pass,rows))
        name == "controls" && (ok &= all(r->r.status in (:skip,:miss),rows))
    end
    ok
end
main(ARGS) || exit(1)
