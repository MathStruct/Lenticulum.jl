# Writes `fixtures/model_affine1.safetensors`, a model whose factor type `Test.Affine` still has version 1 (portable.jl has version 2 and its migration).
# The file stays as it is: it stands for those that were written before a change. Run with `julia --project=<the test environment> make_portable_fixture.jl`.
using Mycelium, LenticulumCore
const LC = LenticulumCore

struct Affine <: LC.AbstractLenticulumFactor
    width::Int
end
LC.channels(f::Affine) = (LC.Channel(:x, f.width), LC.Channel(:y, f.width))
LC.portable_description(f::Affine) = (; f.width)
LC.portable_construct(::Type{Affine}, d::NamedTuple) = Affine(d.width)
LC.portable_shapes(f::Affine) = (; ps = (; W = (f.width, f.width + 1)), st = (;))
register_portable!("Test.Affine", Affine)

W(k) = (; W = [k 2k 5k; 3k 4k 6k] .* 1.0)
b = GraphBuilder()
foreach(v -> variable!(b, v, 2), (:x, :y, :z))
a = Affine(2)
factor!(b, :one, a; params = :tied); connect!(b, :one, :x, :x); connect!(b, :one, :y, :y)
factor!(b, :two, a; params = :tied); connect!(b, :two, :x, :y); connect!(b, :two, :y, :z)
factor!(b, :own, Affine(2)); connect!(b, :own, :x, :x); connect!(b, :own, :y, :z)
plate!(b, :pts, 2) do q, i
    variable!(q, :w, 2)
    factor!(q, :p, Affine(2); tie = false); connect!(q, :p, :x, :x); connect!(q, :p, :y, :w)
end
factor!(b, :c, OverlayFactor(:u => Affine(2), :v => Affine(2))); connect!(b, :c, :x, :x)
g = build(b)
ps = NamedTuple{parameter_keys(g)}((W(1), W(2), W(3), W(4), (; u = W(5), v = W(6))))
save_model(joinpath(@__DIR__, "..", "fixtures", "model_affine1.safetensors"), g, ps; step = 12)
