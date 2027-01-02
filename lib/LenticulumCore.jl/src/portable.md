#implementation

> A factor with its parameters and state in one file, as a description plus arrays: `save_node`, `load_node`, and the registry of the types that may appear in such a file. Backlog row O2, wanted for saved models ([[LP-127 Production readiness and compositional learning]]). Whole graphs and trainings (Q66) are stored in the same format by Mycelium's `save_model`: `lib/Mycelium.jl/src/portable.md`.

> Sources: original to this repository; the container is the safetensors format (github.com/huggingface/safetensors, its README is the specification). code: `portable.jl`; the factors of Lenticulum are registered in `lib/Lenticulum.jl/src/portable.jl`; tests: `lib/LenticulumCore.jl/test/portable.jl`, `lib/Lenticulum.jl/test/portable_nodes.jl`.

## What is stored

A node is three things: a **registered type tag with a version**, the **constructor's arguments as plain data**, and the trees `ps` and `st`. Every array of the three goes into the file as raw bytes; the rest is text.

No function, closure or Julia type is stored, and Julia's `Serialization` is not used: its format may change with the Julia version, and reading it can run code. A name from the file is looked up in the registry of
this process, and nothing else is reachable from it. Reading does not evaluate, `include` or look up a name in a module.

## Where the code lives

- The container, the plain-data codec and the registry are in LenticulumCore, below every package that defines factors, so that Mycelium (graphs and trainings, Q66) uses them and VariationalDiffusion can.
- A type is registered by the package that owns it.

## The format

One file per node or model, a valid **safetensors** file: 8 bytes with the header's length (little-endian), a JSON header, then the arrays one after another without gaps.

| considered | why not |
|---|---|
| HDF5 / JLD2 | HDF5 is a large binary dependency; JLD2 stores Julia types by name and rebuilds them, which is what must not happen here |
| Arrow | made for tables, a large dependency for a few matrices |
| Julia `Serialization` | not stable, runs code |
| safetensors | a page of specification, memory-mappable, read from Python and Rust too, no code in it by design |

Its reader needs only JSON. Rather than a new dependency there is a strict parser of about a hundred lines in `portable.jl`; it refuses duplicate keys, integers beyond `Int64`, deep nesting and text after the end. The only new
dependency is the standard library `Mmap`.

The header's `__metadata__` holds strings only, by the specification: `lenticulum_format` (the version of the container and the codec), `kind` (`"node"` here, `"model"` for Mycelium's graphs), and `content`, a JSON text with the description. Arrays are ordered by the size of their element, largest first,
so that each one is aligned for its element type and can be mapped. Julia stores columns first and safetensors means rows first, so the shape is written **reversed**: Python sees the transpose of a Julia matrix, and no bytes are moved.

Element types: `Bool`, `Int8` to `Int64`, `UInt8` to `UInt64`, `Float16`, `Float32`, `Float64`. Complex and dual numbers are refused when saving, and so are arrays on a device (move them to the CPU first).

### Plain data

`content` consists of these, and nothing else:

| Julia | JSON |
|---|---|
| `nothing`, `Bool`, `Int`, `String` | `null`, `true`, `3`, `"text"` |
| `Symbol`, `Float16/32/64`, `Rational{Int}` | `{"symbol": "x"}`, `{"float32": "0.1"}`, `{"rational": [1, 3]}` |
| `Tuple`, `NamedTuple` | `{"tuple": […]}`, `{"named": {"A": …}}` |
| `Vector{Any}`: a list of unlike things, which may be long. One in several places is written once for each, up to a million elements in all | `{"list": […]}` (format 2) |
| `Array` | `{"array": "ps/A", "eltype": "F32", "size": [2, 3]}`, the name of a tensor of the file, with the element type and size it must have |
| a view or a reshape of an `Array` without gaps | the same; it comes back as an `Array` |
| `Diagonal`, `Symmetric` of an `Array` | `{"diagonal": …}`, `{"symmetric": …, "uplo": "U"}` |
| a registered type | `{"object": "Lenticulum.GaussianFactor", "version": 1, "data": {"named": …}}` |

Views matter because `train!` returns parameters that are views of one flat vector. A view with gaps is refused.

Floats are written as Julia prints them, which reads back to the same number; the payload of a `NaN` outside an array is not kept. A registered type can hold another one (a noise prior, a likelihood, the two members of a `ComposedFactor`), each with a version of its own.

## How a type registers itself

```julia
LenticulumCore.portable_description(f::MyFactor) = (; dim = f.dim, noise = f.Q)      # the arguments, as plain data
LenticulumCore.portable_construct(::Type{MyFactor}, d::NamedTuple) = MyFactor(d.dim; noise = d.noise)
LenticulumCore.portable_shapes(f::MyFactor) = (; ps = (; A = (f.dim, f.dim)), st = (;))     # sizes; `nothing` in place of a tree: not checked
__init__() = LenticulumCore.register_portable!("MyPackage.MyFactor", MyFactor; version = 1)
```

- `portable_construct` goes through the type's checked constructor, so a file cannot make a factor that the constructor would refuse.
- **It checks the stored form before it calls that constructor**, where the constructor would expand something small: a covariance given as a number with a dimension from the file becomes an n × n matrix. What a description holds is the full array, so anything else is refused.
- A type that holds other registered objects with parameters says where these are: `portable_members(::Type{MyPair}, d) = ((:first,) => (:first,), …)`, path in the description to path in `ps` and `st`. Their migrations need it.
- **It says which arrays it keeps.** `portable_shared(::Type{MyBelief}) = (:η, :Λ)` names the arguments whose arrays the object holds itself after construction, not copies. Such an array can be shared with the rest of the file (see below). The claim is checked for every object, by identity.
- After construction the new object is described again and compared with the description it came from, **when saving as well as when loading**. A constructor that rounds, symmetrises or drops something is therefore noticed when the node is saved, not after the original is gone.
- The registration is in `__init__`, because an entry made while a package is precompiled into the table of another package is not kept.

**Initialisers.** Many factors hold a function that draws the initial parameters. It is code, and it is not needed once the parameters exist. The description records `:default` when it is the constructor's own, which is then restored, and `:custom` otherwise. A factor loaded with a
`:custom` one works in every respect but `initialparameters`, which throws and says why. (Lenticulum's `portable.md` tells how the default is recognised.)

**Factors that hold a function in their model** (a `NonlinearFactor`'s ``f``) are refused when saving, with the reason (`portable_refusal`).

## Beliefs and random generators

The beliefs of this package are registered, as the messages of a stored training (not `LogPotentialBelief`, which holds a function). They name their arrays in `portable_shared`: messages share precisions, and the batched rules of Mycelium recognise a shared one by identity.

`Random.Xoshiro` is stored as its state, five `UInt64`: the four words of xoshiro256++ and the one that Julia uses to split tasks. The test draws the same numbers after loading. Refused, with the reason: the generator of the running task (`Random.default_rng()`; store `copy(rng)`, which is a `Xoshiro`), `MersenneTwister` (its state is not documented) and `RandomDevice` (it has none).

## Versions

Two numbers, for two kinds of change.

- `lenticulum_format` changes when the container or the codec does. A reader refuses a number above its own. It is **2** since Q66: lists, and the kind `"model"`. A file of format 1 is read as before; `lib/Lenticulum.jl/test/fixtures/node_format1.safetensors` was written by the code of O2 and is loaded in the tests.
- Each registered type has its own `version`, raised when its description or its parameters change. A file with version `v` below the current one is passed through
  `portable_migrate(T, Val(v), d, ps, st) -> (d, ps, st)`, one step at a time, before the constructor sees it. A version above the current one, or a step without a method, is refused.
  For an object inside another one the outer object is migrated first and then the inner one, with its own part of the trees if `portable_members` names it; otherwise `ps` and `st` are `nothing`. An object may have several places there (untied replicas of one factor: it is migrated with each, and must come out the same), and several objects one (tied factors: each must make the same parameters, which are kept once). Arrays that are shared (next section) must stay so: a migration may move one, mention it in more places or drop a place. It is refused if something new stands where a shared array was, if there are fewer places than before and something new anywhere, or if a shared array went into the description. That also refuses some migrations that would be right, such as one that drops a shared place and adds an unrelated array.

A release that raises a version keeps a file of the old one in its tests.

## One array in several places

- **`ps` and `st`.** An array that occurs more than once (the same object, as with tied parameters) is written once, and after loading it is again one array. Its second mention costs nothing.
- Two arrays over the same memory that are not the same object (`A` and `vec(A)`) are refused when saving, since they would come back independent.
- **Registered objects** (the factor itself, a belief among the messages). The arrays of the arguments in `portable_shared` take part in this: one that the object, `ps`, `st` or another object holds too is one array again after loading.
  Any other array of an object in the trees that is also used elsewhere there is refused when saving, in whatever order the fields stand: the object's constructor may copy it. So is an object that occurs twice, if it has such arrays.
- **Mutable objects** (a `Xoshiro`, a store of messages) are refused when they stand in two places: they would come back as two, which then go different ways.
- **Empty arrays** have no memory to compare, so they are compared as objects, by the same rules. (Before Q66 an empty array shared with an object came back as two, a finding of the second review of O2.)
- **The factor's other constants** (a covariance, an index set) are always copies of their own, also where the original shared them with `ps` or with each other; its constructor may copy them anyway. A file that names one tensor twice there is refused.

**A state that was left out.** The state of a composite of factors without state may be given as `(;)`. `load_node` returns it with the names of the members, which the factor looks up. The same holds for any tree whose shape has no array.

**The writer asks the reader.** `save_node` runs the reader on the finished header and the arrays in memory before it makes the file, so what could not be read back (``1/0`` as a fraction, more than 32 dimensions) is refused when saving.

**A full disk.** Julia's `write` to a file does not throw when only a part fits. `save_node` therefore compares the size of the new file with what it should be before it replaces the old one; if it is short, it throws a `PortableError` and the old file stays.

**Permissions and links.** The file that replaces an old one gets the old one's permissions (read, write, execute), and only the owner can read it while it is written. Its owner, access lists and other attributes are those of any new file. If the path is a symbolic link, the file it points to is replaced and the link stays; a link to nothing is refused. Other hard links keep the old content.

## Loading data that is not trusted

Everything is checked before it is used, and a failure is a `PortableError` that names the place in the file: unknown tag, kind or version, a missing or additional argument, an argument of the wrong type, a tensor whose bytes do not match its shape and element type, a
tensor that differs from what the description says of it, one that nothing refers to, gaps, overlaps, a file that is too short or too long, a `Bool` that is neither 0 nor 1, parameters of the wrong names or sizes. Arrays are allocated only after their size was compared with the size of the file, a tensor is read once however often it is named, and constructors do not see a number where an array belongs.
The test "a small file does not make a large factor" changes each integer of each registered type of Lenticulum to 3000, with the arrays kept, replaced by a number, by `nothing` or by a diagonal, and bounds what loading allocates by 20 MB (one 3000 × 3000 matrix has 72 MB). It covers the types of the two packages, not a registration made elsewhere.

What this does not promise: the numbers can be anything of the right shape (also `NaN`), and there is no signature, so a file that was altered with care loads. A large file makes large arrays, and its names stay in Julia's symbol table.

## Reading by memory map

`load_node(path; mmap = true)` maps the arrays of `ps` and `st` instead of reading them. They are ordinary `Array`s, but **read-only**. Never write into one, and copy them before training or any in-place update: a write throws on Julia 1.13 (not always the right error) and **ends the process** with a segmentation fault on 1.12.7. That is Julia's handling of any read-only map, seen without this package too. The file must not be changed or shortened in place while it is mapped; `save_node` does not do that, it writes a new
file beside the old one and renames it. Constant arrays of the factor may be copied by its constructor. A mapped `Bool` array is read once, to check it.

## What was checked

- A file written out by hand from the tables above loads, so the format is pinned by a test and not only by its own writer.
- Every truncation of a small file and 3000 randomly damaged copies give a `PortableError` or a node, never another error.
- Once by hand (2026-12-31, not in the repository): the `safetensors` package for Python reads a file of `save_node`, with the shapes reversed as described.
- Once by hand, a relation of 96 MB (`GaussianFactor(4000 => 2000)`), saved and loaded in different processes, read and mapped: equal.
- Beliefs, lists, views, generators and shared arrays of objects: `lib/LenticulumCore.jl/test/portable.jl`, each round trip compared bit for bit and the sharing by identity (Q66).
- Not checked: a big-endian machine (refused), Windows (renaming over a file that is mapped may fail there).
