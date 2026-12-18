---
title: "Compiler walkthrough (unfinished)"
slug: "compiler-walkthrough"
date: "2026-12-16"
summary: "An (over)simplified walkthrough of a general-purpose MLIR compiler lowering path."
---

**WORK IN PROGRESS**

Compiler engineering is painful, and every head must bow.

I really look up to the [JuliaLab](https://julia.mit.edu/) members and LLVM/MLIR co-authors, because they're always so helpful despite having awe-inspiring technical expertise.

If we're working on bespoke models, we need a general-purpose compiler to support a wide variety of operations, and we need to understand this compiler to develop taste in machine learning frameworks and how we approach array programming.

We'll walk through an (over)simplified lowering path using Multi-level Intermediate Representation, **MLIR** [(Lattner et al., 2020)](https://arxiv.org/abs/2002.11054).

> **Lowering path**
>
> Typical sketch of general-purpose deep learning compiler, lowering from language/code to hardware instruction set [(Wen et al., 2026)](https://arxiv.org/abs/2611.04273).
>
> ![Lowering path diagram](../../images/lowering-path.png)

---

### What is MLIR?

An **Intermediate Representation (IR)** is an abstraction level and representation of the program to compile, sitting in between the high-level language/code and the hardware backend's machine instructions.

MLIR is an open-source stack with multiple of these IRs. It progressively lowers a program through them, each responsible for different abstractions and optimisations. When developing a new compiler, each of these can be used or ignored as needed, (similar to importing Python modules - you take what you need).

Because of this modularity, MLIR is big in the alternative accelerator space, since a new hardware vendor can reuse high-level IRs and optimisations without having to rewrite decades of core compiler infrastructure. They just have to retarget the lower end to their hardware's runtime and programming model.

It's like a construction toolkit, used in noteworthy projects like:

* [XLA](https://openxla.org/xla): what JAX compiles with
* [IREE](https://iree.dev/): a comprehensive compiler + runtime that supports a broad range of hardware and machine learning frameworks

We'll walk through a typical lowering path to develop familiarity with MLIR-like compilers, mostly because my preferred toolkit generally involves some mix of:

* [JAX:](https://docs.jax.dev/en/latest/) high-performance array programming and autodifferentiation (AD) for bespoke models/scientific computing. With [NNX](https://flax.readthedocs.io/en/latest/nnx_basics.html), [Grain](https://github.com/google/grain), and [Orbax](orbax.readthedocs.io/en/latest/) to abstract away multi-device neural network design, data loading, and model checkpointing.
* **Julia [Reactant](https://enzymead.github.io/Reactant.jl/stable/):** an XLA compiler for [Julia](https://julialang.org/), which is more performant and functional-programmable than Python (speed of C, high-level mathematical syntax). Often paired with [Enzyme](https://github.com/EnzymeAD) for first-class (bleeding-edge) AD performance - not quite available through JAX for deep learning yet.

---

### Frontend funnel

Starting from a simple Python matmul:

```python
# A: 128x256, B: 256x128, C: 128x128
C = A @ B
```

*High-level code for matrix multiplication. Needs to be translated into machine code that hardware can run.*

We'll choose an export format supported by multiple general-purpose deep learning languages, independent of the hadware backend that runs it.

Here: [StableHLO](https://openxla.org/stablehlo/spec), which is a standardised set of named deep learning operations that JAX, PyTorch, TensorFlow can export to, acting as our bridge from multiple frontends to a single lowering path.

```mlir
// Many matmul-shaped ops can be described by dot_general (e.g. conv2D)
%C = stablehlo.dot_general %A, %B,               // Generalised named reduction 
    contracting_dims = [1] x [0],                // Reduce along 256-dim for [A] x [B]
    batching_dims = [] x []                      // Batch parallelism option for [A] x [B]
    : (tensor<128x256xf32>, tensor<256x128xf32>) // Types and shapes
    -> tensor<128x128xf32>
```

*StableHLO describes a program with named ops on single-static assignment (SSA) tensors.*

An SSA tensor is an abstract, immutable array variable.

SSA means that when `%A`, `%B`, `%C` are defined, they're never repurposed or reassigned in the module. Immutability and SSA are important to maintain at the higher levels of our lowering path, since they facilitate certain optimisation passes before we lower further into IRs/dialects with mutability involved.

StableHLO has ~**100 different named operations.** These can be combined in many different permutations and arrangements inside StableHLO modules to describe general-purpose JAX/PyTorch programs.

---

### Optimisation dialect 1: `linalg`

Due to the vast (near-infinite) amount of patterns that can be formed this way, it's **impossible to hand-write optimised programs for every arrangement,** so unlike a hard-coded (single-program) LLM lowering path or inference engine with hand-crafted CUDA kernels, we need another IR that lends itself better to general, open-ended optimisations.

So this is where the real complexity starts to come in: iteration space and [polyhedral-like optimisations](http://polyhedral.info/). I'm grateful to have been walked through this by a compiler legend, and [this blog](https://research.facebook.com/blog/2018/2/announcing-tensor-comprehensions/) can provide more context on the history and core ideas, but the key idea is that a generic representation is indeed available, because...

> Most of machine learning is just loops

```
# Matrix multiplication A @ B
C[i,j] = 0
for i in 1:128:
    for j in 1:128:
        for k in 1:256:
            C[i,j] += A[i,k] * B[k,j]
```

*PSEUDOCODE: matrix multiplication as for loops*

MLIR's `linalg` dialect also has named ops like StableHLO. However, the real value-add is when you use a loop-like representation to canonicalise all of them into a generic type: *`linalg.generic`.*

> `linalg.generic` describes one loop body.

It maintains immutability and SSA for optimisation purposes, whilst still capturing everything needed for linear algebra and algebraic simplifications:

1. The iteration space:

```mlir
// Input iterator space: (i,j,k)
// Output iterator space: 
//  - read (i,k) for %A 
//  - read (j,k) for %B 
//  - write (i,j) for %C
// 
// i = output row
// j = output column
// k = reduction dimension

#A = affine_map<(i, j, k) -> (i, k)>
#B = affine_map<(i, j, k) -> (k, j)>
#C = affine_map<(i, j, k) -> (i, j)>
```

*Three `affine_map`s capture how each loop iterator gets mapped to an access pattern/iterator. The iteration space is 3D, because we have an ordered 3-tuple for our coordinates: `(i, j, k)`. For every combination of `(i, j, k)` in the iteration space, `A` is read at `(i, k)`, `B` is read at `(k, j)`, `C` is updated at `(i, j)`. These are surprisingly versatile, e.g. a stride-2 conv2D might look like `#input = affine_map<(h, w, kh, kw) -> (2*h + kh, 2*w + kw)>`.*

1. The indexing map:

```mlir
 ... {

    // For each (i,j,k), determine which affine_map yields each
    // SSA scalar inside the loop body block below
    // e.g. %a <= A[i, k] for i in 1:128, k in 1:256
    indexing_maps = [#A, #B, #C],

    // Describe the meaning of each iterator (i,j,k).
    iterator_types = [
        "parallel",  // i: independent output rows
        "parallel",  // j: independent output columns
        "reduction"  // k: accumulate into same output
    ]

} ins( ...
```

*Just before the loop body and computation is defined, an accessing pattern is established to describe where the SSA scalars inside the body even come from using the `(i, j, k)` provided.*

Using these, `linalg` can describe what would otherwise be a very long block of SSA code by describing a ***loop body*** without reassigning or creating new SSA immutables:

```mlir
#A = affine_map<(i, j, k) -> (i, k)>
#B = affine_map<(i, j, k) -> (k, j)>
#C = affine_map<(i, j, k) -> (i, j)>

%C = linalg.generic {
    indexing_maps = [#A, #B, #C],
    iterator_types = [
        "parallel",
        "parallel",
        "reduction"
    ]

} ins(
    %A, %B :
    tensor<128x256xf32>,
    tensor<256x128xf32>
) outs(
    %init : tensor<128x128xf32>
) {
      ^bb0(%a: f32, %b: f32, %acc: f32):       // SSA scalars defined by `indexing_maps`, e.g. %a <= A[i,k] at this iteration (i,j,k)
        %product = arith.mulf %a, %b : f32     // local SSA for multiply
        %sum = arith.addf %acc, %product : f32 // local SSA for updated acc
        linalg.yield %sum : f32                // body output

} -> tensor<128x128xf32>
```

*Matrix multiplication as a `linalg.generic`*

The compiler needs all of this information to understand which computations are independent, which share data, which can be reordered, and which can be executed together. The `linalg.generic` records all of that in minimal code, and has off-the-shelf transformation passes for:

* **tiling:** how should we split up large arrays efficiently to use an NxN systolic array optimally, and group related ops into tiles for data reuse + reducing memory traffic?
* **parallelisation:** which pairs of elements in two arrays have no dependence on each other in the computational graph, such that we can maximise pipelining and utilisation of the systolic array?
* **fusion:** can two ops, e.g. matmul and gelu activation, be conducted back-to-back (once a result is ready) to minimise memory writebacks, (compute -> SRAM -> compute -> SRAM -> ...)?

---

### Optimisation dialect 2: `affine`

Once a compiler understands the iteration space and data-access patterns, it can reason about different ways to execute the computation and plan memory access. This is even closer to **[polyhedral compilation](http://polyhedral.info/)**, but `affine` is still a lightweight version.

Polyhedral compilers represent loop iterations and memory accesses using mathematical objects such as [integer sets](https://www.jeremykun.com/2025/10/19/isl-a-primer/) and affine maps (above). They can then use [(Integer) Linear Programming (ILP)](https://en.wikipedia.org/wiki/Integer_programming) to reason about dependencies and check whether loop transformations are legal. Thinking back to the pseudocode loop matmul representation, the loop bounds can be viewed as a three-dimensional region of integer points, **a polyhedra**.

```mlir
// Every point inside the polyhedra (i,j,k) is one multiply-accumulate.
#domain = affine_set<(i, j, k) : (
    i >= 0,        // i starts at 0
    127 - i >= 0,  // i < 128

    j >= 0,        // j starts at 0
    127 - j >= 0,  // j < 128

    k >= 0,        // k starts at 0
    255 - k >= 0   // k < 256
)>
```

*Integer set: the domain and geometry of the iteration space `(i, j, k)`*

Instead of treating loops as arbitrary sequences of instructions, the compiler can reason about the ***geometry*** of the iteration space. It's the same problem class as optimising a linear function over a polyhedron defined by inequality constraints - often approached with [the Simplex algorithm](https://en.wikipedia.org/wiki/Simplex_algorithm) which you may be familiar with from linear programming:

> **Simplex algorithm**
>
> ![Simplex algorithm animation image](../../images/simplex.gif)
>
> Simplex algorithm [(unknown, 2008)](https://commons.wikimedia.org/wiki/File:Simplex_example.gif) for solving linear programs (convex optimisation). The animation shows a non-convex map, but initialises the simplex in a convex region, converging to a local minima in a few steps via a series of linear transformations applied to the simplex vertices. Whilst not an exact fit, polyhedral compilers use similar ideas to ILP to find an optimal transformation that minimises memory latency or maximises parallelism without breaking data dependencies.

Polyhedral compilers can answer whether iterations can be reordered, partitioned, or executed in parallel while preserving dependencies and optimising/favouring contiguous memory accesses. However, going [full poly](https://www.youtube.com/watch?v=8ZcqaolcjUI) is avoided in MLIR due to the exponentially complex task of of going to/from integer set space and the loop-based format.

Instead, `affine` is "lightweight" - retaining the analytical power of polyhedral form while keeping the IR in a native, SSA-compatible loop structure and avoiding the exponential compile times.

```mlir
affine.for %i = 0 to 128 {
    affine.for %j = 0 to 128 {
        affine.for %k = 0 to 256 {

            // Load A[i,k].
            %a = affine.load %A[%i, %k]
                : memref<128x256xf32>

            // Load B[k,j].
            %b = affine.load %B[%k, %j]
                : memref<256x128xf32>

            // Load the current accumulator
            %acc = affine.load %C[%i, %j]
                : memref<128x128xf32>

            // MAC
            %product = arith.mulf %a, %b : f32
            %sum = arith.addf %acc, %product : f32

            // Store updated output
            affine.store %sum, %C[%i, %j]
                : memref<128x128xf32>
        }
    }
}
```

*Compared to a `linalg.generic` loop body, `affine` moves away from abstract SSA tensors to memory accesses, but the dialect still captures loop bounds and affine indexing expressions. It also offers off-the-shelf transformation passes similar to `linalg`.*

This makes `affine` well-suited for analysis and optimising data movement.

E.g., `affine.load %A[%i, %k]` doesn't depend on `j`, so the same `A` element can potentially be reused across multiple output columns. Similarly, `affine.load %B[%k, %j]` doesn't depend on `i`, so `B` elements can potentially be reused across output rows.

Unlike `linalg.generic`, which deals in iterators and indexing maps, `affine` uses control flow and memory ops such as:

* `affine.for`
* `affine.if`
* `affine.apply`
* `affine.load`
* `affine.store`

This allows it to draw ideas from more traditional polyhedral compiler transformations for its optimisation passes, which is explained in great detail through this [Medium post](https://medium.com/@zhen8838/hands-on-polyherdal-affine-loop-fusion-ffb398b0ae60).

There's also the `scf` dialect which can be lowered to after `affine` optimisations. This has similar control flow: `scf.for`, `scf.if`, `scf.while`, `scf.parallel`, and `scf.forall`, so it's close in nature to `affine`, but with less of the constraining properties that make `affine`'s optimisations possible. As a result, it's more desirable to target `scf` at these lower levels - closer to the hardware programming model since we've gone through the optimisation passes already.

---

### Bufferisation

Either before or after `affine`, at some point a general-purpose compiler must represent actual memory, so it can reason about:

* allocation
* buffer reuse & release
* aliasing
* layouts & access
* lifetimes

It's generally preferable to avoid this stage for as long as possible, since high-level, immutable SSA tensors are easier to reason about for linear algebra and algebraic simplifications.

These decisions are hardware-dependent, e.g., a GPU has a different memory hierarchy from a CPU. Buffers are difficult to work with, but MLIR abstracts most of the complexity away, and `linalg`/`affine` transformations can apply to either `memref`s or SSA tensors.

```mlir
tensor<128x128xf32> // immutable SSA tensor
memref<128x128xf32> // structured reference to memory

// Allocate buffer for output
%C = memref.alloc() : memref<128x128xf32>

// Read element
%value = memref.load %C[%i, %j]
    : memref<128x128xf32>

// Write element
memref.store %new_value, %C[%i, %j]
    : memref<128x128xf32>
```

*A `memref` describes storage that can be read and written.*

They aren't just pointers, and can be conceptually thought of like:

```mlir
struct MemRef {
    float* data;        // Pointer to underlying memory buffer
    int offset;         // Starting offset in elements, (where does read begin)
    int sizes[2];       // Dimensions
    int strides[2];     // Distance between elements along each axis
};
```

*Simplified model for `memref`, detailing everything the compiler needs to know - where it is, how big, and how to access. For example, `memref<3x4xf32, strided<[4, 1]>>` suggests that 3x4 fp32 values are stored somewhere in memory, perhaps written back from some previous computation. Moving 1 row advances 4 elements; moving 1 col advances 1 element.*

---

I hated studying computer systems in university. The exams and ideas had a lot of arithmetic and memorisation, but I always preferred algebra growing up.

<figure class="ozaki-figure">
  <img src="../../images/transcript.png" alt="Exam transcript exerpts" loading="lazy" />
  <figcaption><strong>Exam transcript excerpts:</strong> Ironically, I immediately went on to found a chip design company.</figcaption>
</figure>

I thought compilers would be the same, but as you can hopefully see, I was completely wrong. This sort of work is right up my alley.

The standout feature for me is the pseudo-polyhedral aspect of MLIR. You can read about how its design has been simplified from the traditional polyhedral form below.

> **[MLIR: The case for a simplified polyhedral form](https://mlir.llvm.org/docs/Rationale/RationaleSimplifiedPolyhedralForm/)** - *Chris Lattner*
>
> A historical design proposal comparing the traditional polyhedral form with MLIR's simplified approach, whilst explaining the trade-offs to both.

Polyhedral tools give MLIR access to fast (at compile-time), mathematically-guaranteed loop transformations that are very broadly applicable - across different hardware and workloads beyond AI.

As we briefly discussed in the intro, understanding the lowering path is pretty useful:

### 1. Machine learning taste

It helps us develop taste in machine learning frameworks.

E.g., [Enzyme](https://github.com/EnzymeAD/enzyme) performs autodiff directly on MLIR dialects (such as StableHLO, linalg, or scf).

Differentiating at these lower-level IRs lets it reuse existing compiler optimisations.

> *The backwards pass inherits every optimisation the forward pass earned.*

Hence Enzyme is usually faster and sometimes more versatile than your typical `.grad`. I used it for prototyping my model in this [early repo.](https://github.com/PritRaj1/julia-kaem)

### 2. Compiler taste

Everything has trade-offs. Ensuring success across the full stack requires understanding them and making bets.

E.g., [Luminal (YC S25)](https://www.luminal.com/) has pretty much adopted the opposite philosphy to MLIR's analytic approach for LLM inference, using empirical optimisation on a compiled program's performance in benchmarks.

This has a potentially higher performance ceiling for narrowly defined inference workloads, whereas MLIR has a much stronger foundation for general-purpose compiler construction and predictable optimisation.

<figure class="video-embed">
  <div class="video-frame">
    <iframe
      src="https://www.youtube-nocookie.com/embed/0uj9lMI-sIo"
      title="Search-based Deep Learning Compilers - Luminal"
      loading="lazy"
      referrerpolicy="strict-origin-when-cross-origin"
      allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
      allowfullscreen
    ></iframe>
  </div>
  <figcaption>
    <strong>Search-based Deep Learning Compilers:</strong> Luminal founder Joe Fioti explains how
    they replace handwritten kernels with a 12-op static graph lowered to CUDA via search.
  </figcaption>
</figure>

> Where a polyhedral compiler answers what transformations are legal and structurally promising, a search-based compiler will attempt to discover what actually performs best empirically, using non-convex optimisation to maximise benchmark performance.

However, the standard MLIR path is targetting more general and broad workloads, even beyond AI. A better point of comparison for inference optimisation might be [PolyBlocks](https://docs.polymagelabs.com/), which is available as a vLLM plugin, and also integrates MLIR.
