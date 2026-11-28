# Q22: the sweeps read beliefs from the store without their `Message` (`_belief`). Under AD such a
# read of a store built inside the differentiated code must give the gradient of the indexing read
# it replaced (`MyceliumChainRulesCoreExt`), and a structural cotangent of the store's `beliefs`
# must become one `Message` cotangent per edge (`_edge_tangent`).
module Q22StoreAD
using Mycelium, LenticulumCore, Zygote, ForwardDiff, Test
using Mycelium: EdgeMessages, Message
using LenticulumCore: GaussianBelief

const Λ = [2.0 0.3; 0.3 1.0]
store(x) = EdgeMessages(Any[Message(GaussianBelief(x, Λ, false), 2), nothing, Message(GaussianBelief(2x, Λ, false), 1)])
read_beliefs(x) = (w = store(x); sum(Mycelium._belief(w, 1).η) + 3 * Mycelium._belief(w, 3).η[2])
read_messages(x) = (w = store(x); sum(w[1].belief.η) + 3 * w[3].belief.η[2])

@testset "Q22: store reads without Message under AD" begin
    x = [0.7, -0.2]
    @test Zygote.gradient(read_beliefs, x)[1] ≈ Zygote.gradient(read_messages, x)[1] ≈ [1.0, 7.0]
    @test ForwardDiff.gradient(read_beliefs, x) ≈ [1.0, 7.0]
    ext = Base.get_extension(Mycelium, :MyceliumChainRulesCoreExt)
    d = ext._edge_tangent((beliefs = Any[(η = [1.0, 0.0],), nothing, nothing],))
    @test d[1] == (belief = (η = [1.0, 0.0],), iteration = nothing) && d[2] === nothing && d[3] === nothing
end
end # module Q22StoreAD
