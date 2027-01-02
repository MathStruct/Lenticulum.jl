# T4: one protocol for comparing inference methods on graphs whose wiring varies in one property at a time: chain length and masks,
# treewidth, rare events against conflicting evidence, singular noise, contradictions, edits, and the fixtures of
# `bench/adversarial/`. The protocol is `bench/compositional/PROTOCOL.md`; every run is a row, also one that fails.
#
#   julia --project=bench bench/compositional.jl                    full size, writes bench/compositional/results/full.tsv (about 20 min)
#   LENTICULUM_SMOKE=true julia --project=bench bench/compositional.jl        small, writes to $OUT or a temporary folder
#   … bench/compositional.jl chain width                            only these families
#   … --out=DIR                                                     write there
# The summary is computed from the rows: julia bench/compositional/summary.jl <file.tsv>
#
# Results and what they mean: `vault/Gaussian Graphs/Compositional Benchmark.md`.
const SMOKE = get(ENV, "LENTICULUM_SMOKE", "false") == "true"
include("compositional/summary.jl")
if all(startswith("--"), ARGS)
    include("compositional/parallel.jl")     # groups of families in processes of their own, then one table
    exit()
end
using Lenticulum, LenticulumCore, Mycelium, MyceliumLearning, LinearAlgebra, LuxCore, Random, Printf, Logging
@isdefined(provenance) || include(joinpath(@__DIR__, "provenance.jl"))

# The models of other benchmarks, without their runs. RxInfer takes long to load and compile, so it runs only at full size.
module Wide; include("gain_bounds.jl"); end                # wide_graph; and grid_graph by way of divider.jl
module Switches; include("switching_elimination.jl"); end  # instance, enumerated, answers, budgeted
module Fixtures                                            # the adversarial cases and the library's adapters for them
include("adversarial/Adversarial.jl")
include("adversarial/families.jl")
end
module Chains; include("kalman_chain.jl"); end              # ssm_data, ssm_lenticulum_graph
SMOKE || include("compositional/rxinfer.jl")
include("compositional/reference.jl")
include("compositional/record.jl")
include("compositional/families.jl")
include("compositional/families2.jl")

function main(args)
    BLAS.set_num_threads(1)
    named = filter(a -> !startswith(a, "--"), args)
    unknown = setdiff(named, first.(FAMILIES)); isempty(unknown) || error("unknown families: ", join(unknown, ", "))
    size_ = SMOKE ? "smoke" : "full"; out = output_folder(args)
    name = isempty(named) ? size_ : size_ * "-" * join(named, "-")
    path = joinpath(out, name * ".tsv")
    rows = Any[]
    open(path, "w") do io
        print(io, "# "); provenance(io)
        println(io, "# T4 compositional benchmark, size ", size_, "; protocol: bench/compositional/PROTOCOL.md"); write_header(io)
        SINK[] = io
        for (family, run_family) in FAMILIES
            isempty(named) || family in named || continue
            seconds = @elapsed new = run_family()
            append!(rows, new)
            @printf("%-10s %5d rows  %6.1f s\n", family, length(new), seconds); flush(stdout)
        end
    end
    table = summarise(path)
    write(joinpath(out, name * ".md"), table)
    println("\n", table, "\nRows: ", path)
    # a script that checks nothing passes always: exact methods have to be exact where the problem is easy, controls have to fail
    check(rows)
end

abspath(PROGRAM_FILE) == (@__FILE__) && main(ARGS)
