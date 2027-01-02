# The shards of this suite (Q50). LENTICULUM_TEST_SHARD = "k/n" runs the k-th of n parts; unset, all of it.
# CI.yml runs the fast tier in three jobs and Slow.yml the slow tier in four. The parts are balanced by the
# seconds below, measured on GitHub's runners (runs 50839788484 and 50839788539, 2026-12-21; the time between
# two test summaries, compilation included). They need not be exact: a wrong number costs balance, not coverage.
#
# Every file that runtests.jl includes is listed exactly once, or the run fails. A row is one unit: files that
# use each other's fixtures share a row and always run together, in the order of runtests.jl.
const TEST_SHARD = let s = get(ENV, "LENTICULUM_TEST_SHARD", "1/1"), m = match(r"^([1-9]\d*)/([1-9]\d*)$", s)
    m === nothing && error("LENTICULUM_TEST_SHARD must be \"k/n\" with 1 ≤ k ≤ n, not $(repr(s))")
    k, n = parse.(Int, m.captures)
    k <= n || error("LENTICULUM_TEST_SHARD must be \"k/n\" with 1 ≤ k ≤ n, not $(repr(s))")
    (k, n)
end

# (files, seconds in the fast tier, seconds in the slow tier)
const SHARD_UNITS = [
    (["runtests.jl"], 95, 0),                 # the testsets written in runtests.jl itself
    (["learnable_noise.jl"], 0, 212),
    (["game_composition.jl"], 8, 0),
    (["gaussian_structure_search.jl"], 10, 0),
    (["hierarchical_models.jl"], 7, 0),
    (["exposure.jl"], 26, 0),
    (["gradient_couplings.jl"], 169, 0),
    (["coupled_keys.jl"], 0, 521),
    (["coupled_spec.jl"], 0, 238),
    (["structure_compile.jl", "erased_trees.jl"], 0, 62),                   # _i1_chain
    (["switching_constraint.jl"], 42, 0),
    (["gibbs_incremental.jl"], 10, 0),
    (["mixture_rules.jl", "cluster.jl", "exact_report.jl"], 274, 0),        # MR_*, CL_*
    (["regime.jl"], 80, 0),
    (["regime_plate.jl"], 187, 372),
    (["cluster_flat.jl"], 105, 0),
    (["gh15_nonlinear_tree.jl"], 2, 0),
    (["sweep_spectrum.jl", "graph_batch.jl"], 100, 0),
    (["em.jl", "gaussian_oracle.jl", "solver_caches.jl", "i3_spanning_trees.jl"], 93, 0),  # em_lines_*, GaussianOracle
    (["validate_parameters.jl"], 1, 0),
    (["rq008.jl"], 1, 0),
    (["precompile_workload.jl"], 30, 0),
    (["overlay.jl"], 25, 0),
    (["structure_edits.jl"], 4, 0),
    (["incremental_inference.jl"], 35, 0),                                  # measured in a cloud session
    (["mean_field_free_energy.jl"], 60, 0),
    (["plates.jl"], 275, 0),
    (["input_data.jl"], 300, 0),                                            # measured in a cloud session
    (["structure_scores.jl"], 130, 0),
    (["train.jl"], 70, 0),
    (["data_loader.jl"], 110, 0),
    (["evidence.jl"], 130, 0),
    (["plate_weights.jl"], 150, 0),                                         # measured in a cloud session
    (["schedule_other_graph.jl"], 75, 0),
    (["lp125.jl"], 10, 0),
    (["lp130.jl"], 130, 0),
    (["shared_relations.jl"], 105, 0),
    (["map_noise.jl"], 65, 0),
    (["glue.jl"], 45, 0),
    (["chain_schedule.jl"], 90, 0),
    (["kalman_smoother.jl"], 60, 0),
    (["hypergradient.jl"], 200, 0),
    (["trajectory.jl"], 60, 0),
    (["normal_gamma.jl"], 30, 0),
    (["portable_models.jl"], 260, 0),         # measured in a cloud container
    (["portable_nodes.jl"], 180, 0),          # measured in a cloud container, not on a runner
    (["collapsed_em.jl"], 150, 0),
    (["edge_diagnostics.jl"], 60, 0),
    (["edge_gates.jl"], 100, 0),
    (["device_transfers.jl"], 60, 0),
    (["grouped_schedule.jl"], 200, 0),
    (["lp124_library.jl"], 130, 0),
    (["structure_search.jl"], 40, 0),
    (["device_spectrum.jl"], 120, 0),
    (["plate_block_duals.jl"], 9, 0),
    (["zygote_cavity.jl"], 0, 526),
    (["lp020.jl"], 62, 0),
    (["lp021.jl"], 12, 0),
    (["lp022.jl"], 19, 0),
    (["lp018.jl"], 2, 0),
    (["lp018_interop.jl"], 1, 0),
    (["lp019_interop.jl"], 3, 0),
    (["allocations.jl"], 14, 0),
    (["jet.jl"], 48, 0),
    (["p30_element_type.jl"], 0, 91),
    (["p31_element_type.jl"], 0, 185),
    (["i25_coupling_weights.jl"], 7, 0),
    (["i18.jl"], 4, 0),
    (["hard_constraint.jl"], 13, 0),
    (["hard_plates.jl"], 98, 0),
    (["extended_inputs.jl"], 5, 0),
    (["p3_no_input.jl"], 4, 0),
    (["p28_no_input.jl"], 10, 0),
    (["p29_rank_tolerance.jl"], 16, 0),
    (["q27_message_costs.jl"], 3, 0),
    (["lp091.jl"], 5, 0),
    (["device_arrays.jl"], 225, 0),
    (["device_graphs.jl"], 0, 78),
    (["device_gradients.jl"], 0, 400),                                        # measured in a cloud session
    (["lp092.jl"], 21, 0),
    (["lp094.jl"], 34, 0),
    (["lp113.jl"], 31, 0),
    (["lp114.jl"], 109, 0),
    (["lp114_slow.jl"], 0, 18),
    (["device_wide.jl"], 0, 198),
    (["device_inference.jl"], 0, 393),
    (["device_paths.jl"], 0, 61),
    (["eltypes.jl"], 0, 365),
    (["p9_relative_tol.jl"], 124, 0),
    (["extended_plates.jl"], 107, 0),
    (["mixture_extended.jl"], 4, 0),
    (["forms_crossing.jl"], 67, 0),
    (["hard_free_energy.jl"], 38, 0),
    (["hard_overlap.jl"], 211, 0),
    (["hard_gradient.jl"], 0, 344),
    (["hard_inputs.jl"], 121, 0),
    (["split.jl"], 67, 0),
    (["scale_shift.jl"], 340, 0),
    (["residual_queue.jl"], 42, 0),
    (["zygote_keys.jl"], 0, 335),
    (["p34_output_coeff.jl"], 89, 0),
    (["thread_safety.jl"], 1, 0),
    (["ad_matrix.jl"], 298, 1577),
    (["aqua.jl"], 8, 8),
    (["explicit_imports.jl"], 15, 14),
]

"""
    shard_assignment(n; fast, slow) -> Dict(file => shard)

Longest unit first, each into the shard with the least time so far. A function of the table only, so the
jobs of one run agree on it without talking to each other.
"""
function shard_assignment(n; fast, slow)
    seconds(u) = fast * u[2] + slow * u[3]
    load = zeros(Int, n)
    shard = Dict{String,Int}()
    for u in sort(SHARD_UNITS; by = seconds, rev = true, alg = MergeSort)
        k = argmin(load)
        load[k] += seconds(u)
        for f in u[1]
            haskey(shard, f) && error("$f is listed twice in test/shards.jl")
            shard[f] = k
        end
    end
    return shard
end

const SHARD_OF = shard_assignment(TEST_SHARD[2]; fast = FAST_TIER, slow = SLOW_TIER)
const SHARD_SEEN = Set{String}()

"Whether file `f` runs in this process's shard. Called once for every file, whatever the tier."
function in_shard(f)
    haskey(SHARD_OF, f) || error("test file $f is not listed in test/shards.jl; add a row for it, or no shard would run it")
    f in SHARD_SEEN && error("test file $f is included twice by runtests.jl")
    push!(SHARD_SEEN, f)
    return SHARD_OF[f] == TEST_SHARD[1]
end

"At the end of runtests.jl: a row of the table that no include reached is a file that was removed or renamed."
function check_shards()
    unused = sort!(collect(setdiff(keys(SHARD_OF), SHARD_SEEN)))
    isempty(unused) || error("listed in test/shards.jl but not included by runtests.jl: $(join(unused, ", "))")
end
