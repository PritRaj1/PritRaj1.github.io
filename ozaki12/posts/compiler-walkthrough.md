---
title: "1.5. Compiler walkthrough (unfinished)"
slug: "compiler-walkthrough"
date: "2026-12-16"
summary: "An (over)simplified walkthrough of a general-purpose MLIR compiler lowering path."
---

**WORK IN PROGRESS**

Compiler engineering is painful, and every head must bow. This is going to be an uncharming, long-ass post.

I really look up to the [JuliaLab](https://julia.mit.edu/) members and LLVM/MLIR co-authors, because they're always so helpful despite having awe-inspiring technical expertise.

If we're working on bespoke models, we need a general-purpose compiler to support a wide variety of operations, and we need to understand this compiler to develop taste in machine learning frameworks and how we approach array programming.

We'll walk through an (over)simplified lowering path using Multi-level Intermediate Representation, **MLIR** [(Lattner et al., 2020)](https://arxiv.org/abs/2002.11054).

> *This issue is mostly targetted at a technical audience, i.e., others struggling to develop familiarity with MLIR syntax.*

> **Lowering path**
>
> Typical sketch of general-purpose deep learning compiler, lowering from language/code to hardware instruction set [(Wen et al., 2026)](https://arxiv.org/abs/2611.04273).
>
> ![Lowering path diagram](../../images/lowering-path.png)

---

## What is MLIR?

An **Intermediate Representation (IR)** is an abstraction level and representation of the program to compile, sitting in between the high-level language/code and the hardware backend's machine instructions.

MLIR is an open-source stack with multiple of these IRs. It progressively lowers a program through them, each responsible for different abstractions and optimisations. When developing a new compiler, each of these can be used or ignored as needed, (similar to importing Python modules - you take what you need).

Because of this modularity, MLIR is big in the alternative accelerator space, since a new hardware vendor can reuse high-level IRs and optimisations without having to rewrite decades of core compiler infrastructure. They just have to retarget the lower end to their hardware's runtime and programming model.

It's like a construction toolkit, used in noteworthy projects like:

* [XLA](https://openxla.org/xla): what JAX compiles with
* [IREE](https://iree.dev/): a comprehensive compiler + runtime that supports a broad range of hardware and machine learning frameworks

We'll walk through a typical lowering path to develop familiarity with MLIR-like compilers, mostly because my preferred toolkit generally involves some mix of:

| Framework | Description | Ecosystem / Flow |
|---|---|---|
| **[JAX](https://docs.jax.dev/en/latest/)** | High-performance array programming and autodifferentiation (AD) for bespoke models/scientific computing. | [NNX](https://flax.readthedocs.io/en/latest/nnx_basics.html), [Grain](https://github.com/google/grain), and [Orbax](orbax.readthedocs.io/en/latest/) to abstract away multi-device neural network design, data loading, and model checkpointing. |
| **Julia [Reactant](https://enzymead.github.io/Reactant.jl/stable/)** | An XLA compiler for [Julia](https://julialang.org/), which is more performant and functional-programmable than Python (speed of C, high-level mathematical syntax). | Often paired with [Enzyme](https://github.com/EnzymeAD) for first-class (bleeding-edge) AD perfor |

---

## Frontend funnel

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

## Optimisation dialect 1: `linalg`

Due to the vast (near-infinite) amount of patterns that can be formed this way, it's **impossible to hand-write optimised programs for every arrangement,** so unlike a hard-coded (single-program) LLM lowering path or inference engine with hand-crafted CUDA kernels, we need another IR that lends itself better to general, open-ended optimisations.

So this is where the real complexity starts to come in: iteration space and [polyhedral-like transformations](http://polyhedral.info/). I'm grateful to have been walked through this by a compiler legend, and [this blog](https://research.facebook.com/blog/2018/2/announcing-tensor-comprehensions/) can provide more context on the history and core ideas, but the key idea is that a generic representation is indeed available, because...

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

## Optimisation dialect 2: `affine`

Once a compiler understands the iteration space and data-access patterns, it can reason about different ways to execute the computation and plan memory access.

MLIR provides `affine` to help - a dialect that provides optimisations even closer to **[polyhedral compilation](http://polyhedral.info/)**, but still a lightweight adaption of it.

Polyhedral compilers represent loop iterations and memory accesses using mathematical objects such as [integer sets](https://www.jeremykun.com/2025/10/19/isl-a-primer/) and affine maps (above). They can then reason about dependencies and check whether particular loop transformations are legal.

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

*Compared to a `linalg.generic` loop body, `affine` moves away from abstract SSA tensors to memory accesses, but similarly expresses loop bounds and affine indexing expressions.*

Unlike a `linalg.generic` loop, which deals in iterators and indexing maps, `affine` uses control flow and memory ops such as:

* `affine.for`
* `affine.if`
* `affine.apply`
* `affine.load`
* `affine.store`

This form is what allows it to draw ideas from more traditional polyhedral compiler transformations without sacrificing the SSA representation. There's lots of detailed code walkthroughs in this [Medium post](https://medium.com/@zhen8838/hands-on-polyherdal-affine-loop-fusion-ffb398b0ae60).

Overall, it makes `affine` well-suited for analysis and optimising data movement.

E.g., `affine.load %A[%i, %k]` doesn't depend on `j`, so the same `A` element can potentially be reused across multiple output columns. Similarly, `affine.load %B[%k, %j]` doesn't depend on `i`, so `B` elements can potentially be reused across output rows

Thinking back to the pseudocode loop matmul representation, the loop bounds can be viewed as a three-dimensional region of integer points, **a polyhedra**:

$$
D = \{ (i,j,k) \in \mathbb{Z}^3 \mid 0 \leq i < 128,\; 0 \leq j < 128,\; 0 \leq k < 256 \}
$$
*Iteration space: every valid multiply-accumulate iteration, (i,j,k), corresponds to an integer point inside this three-dimensional region.*

Instead of treating loops as just abitrary sequences of control-flow instructions, we represent their iteration spaces as integer points inside geometric regions defined by affine inequalities.

Once the dependencies are understood, the compiler understands which loop transformations are legal to apply on the iteration space, including:

* interchange
* tiling
* skewing
* fusion
* distribution

For example, loop interchange changes the order in which the iteration space is traversed, whereas tiling partitions it into smaller regions.

There is also an optimisation problem here to search for schedules that improve locality, expose parallelism, or reduce execution cost.

This is where [(Integer) Linear Programming (ILP)](https://en.wikipedia.org/wiki/Integer_programming) and related convex optimisation ideas could enter the picture. However, finding a good schedule isn't necessarily the same as solving one linear program, and the optimal schedule depends on the cost model and target hardware.

> **Simplex algorithm**
>
> ![Simplex algorithm animation image](../../images/simplex.gif)
>
> Simplex algorithm [(unknown, 2008)](https://commons.wikimedia.org/wiki/File:Simplex_example.gif) for solving linear programs (convex optimisation). The animation shows a non-convex map, but initialises the (feasible region) simplex in a convex part. It converges on a local minima in a few steps via a series of linear transformations applied to the simplex vertices. Whilst not an exact fit, polyhedral compilers can reason about loops geometrically, (rather than relying entirely on syntactic transformations), to similarly transform  the (iteration) space and produce a more efficient execution order.

While powerful, going [full poly](https://www.youtube.com/watch?v=8ZcqaolcjUI) is avoided in MLIR due to the exponentially complex task of of going to/from integer set space and the loop-based format.

Instead, `affine` is considered "lightweight" - retaining the analytical power of polyhedral form while keeping the IR in a native, SSA-compatible loop structure and avoiding the exponential compile times. You can read about how its design has been simplified from the traditional polyhedral form below.

> **[MLIR: The case for a simplified polyhedral form](https://mlir.llvm.org/docs/Rationale/RationaleSimplifiedPolyhedralForm/)** - *Chris Lattner*
>
> A historical design proposal comparing the traditional polyhedral form with MLIR's simplified approach, whilst explaining the trade-offs to both.

---

## Bufferisation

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

## Lowering dialect 1: `scf`

After all those optimisations, the IR is still too far and over-constrained away from the hardware programming model.

Next up is to lower into more conventional control flow, relaxing `affine`'s additional mathematical constraints, (which enable its reasoning), and moving into a more general-purpose representation.

`scf` provides a more general representation through:

* `scf.for`
* `scf.if`
* `scf.while`
* `scf.parallel`
* `scf.forall`

Particularly new against `affine`: `scf.forall` is useful for expressing independent parallel iterations, whilst `scf.parallel` provides parallel loops with reduction support.

```mlir
scf.for %i = %c0 to %c128 step %c1 {
    scf.for %j = %c0 to %c128 step %c1 {

        %init = arith.constant 0.0 : f32

        %sum = scf.for %k = %c0 to %c256 step %c1
            iter_args(%acc = %init) -> (f32) {

            %a = memref.load %A[%i, %k]
                : memref<128x256xf32>

            %b = memref.load %B[%k, %j]
                : memref<256x128xf32>

            %product = arith.mulf %a, %b : f32
            %next = arith.addf %acc, %product : f32

            scf.yield %next : f32
        }

        memref.store %sum, %C[%i, %j]
            : memref<128x128xf32>
    }
}
```

*Matrix multiplication as `scf`.*

Notice that the reduction over `k` is now represented using `iter_args` and `scf.yield`. Instead of repeatedly using `affine.load`/`affine.store` and accessing accumulator in memory, the loop carries the SSA value (`%acc`) between iterations.

This is one way that MLIR maintains SSA even with mutable memory. The compiler can reason that:

* `i` and `j` are independent output dims
* `k` is a reduction dim
* The accumulator is a carried state
* The output is only written once the reduction finishes

We can also lower scf further into `cf` (Control Flow), which has basic blocks and branching, e.g. `cf.cond_br %condition, ^bb1, ^bb2`

Again, we're lowering away from maths and iteration spaces towards the control-flow and building blocks closer to the hardware backend.

---

## Lowering dialect 2: `vector`

So far, our IRs have kept everything in scalar multiply-accumulates (MACs) for loop-optimising purposes, but it would be impossible to compile millions/billions of these, (it would overwhelm the host), or keep them in an instruction memory. However, we know that modern hardware has more efficient programming models to represent these, (now that we've finished our high-level optimising).

CPUs can be programmed by SIMD (Single Instruction, Multiple Data), and GPUs take it further, executing very large numbers of operations in parallel.

So instead of representing like:

```
for i in range(4): C[i] = A[i] * B[i]
```

We'd ideally have a vectorised form like:

```
C[0:4] = A[0:4] * B[0:4]
```

MLIR's `vector` dialect introduces an abstraction for these operations without immediately committing to any specific hardware ISA.

```mlir
%a = vector.load %A[%i] :
    memref<128xf32>, vector<4xf32>

%b = vector.load %B[%i] :
    memref<128xf32>, vector<4xf32>

%c = arith.mulf %a, %b : vector<4xf32>
```

*Instead of loading and multiplying four individual f32 values, the IR is written to operate on a vector<4xf32>.*

For the matmul op, we use `vector.contract`, which represents a contraction such as a dot product:

```mlir
%result = vector.contract {
    indexing_maps = [...],
    iterator_types = ["parallel", "parallel", "reduction"]
} %A, %B, %C
    : vector<...xf32>, vector<...xf32>, vector<...xf32>
    -> vector<...xf32>
```

*Matrix multiplication vectorised. The exact vector shapes and indexing maps depend on how the program1 was tiled and distributed in the higher-level IRs.*

---

## GPU dialect

We can finally lower the optimised and vectorised program into target-specific instructions, e.g.:

* CPU vector instructions (e.g., AVX2 ARM NEON).
* GPU warp-level operations.
* NVFP4 matmuls on tensor cores, (for the low precision matmuls you might see in B300 inference)

> **CPU core [(Şuayb, 2026)](https://medium.com/@suaybdemir/simd-and-modern-cpu-architecture-f433c9704a05) vs GPU core [(Modal, 2025)](https://modal.com/gpu-glossary/device-hardware/core)**
>
> Beyond the programming model, across vendors: CPU architecture is characterised by small core counts, each with registers, caches, and SIMD execution units, whilst a GPU has many more execution units organised into a heirarchy of SMs, thread blocks, warps + threads.
>
> *However, the differences may be slowly narrowing, (e.g. megakernels, systolic arrays in CPU). In our lifetimes, we may see unified AI CPUs without the exotic software stacks and manufacturing that GPUs necessitate.*
>
> ![CPU core](../../images/cpu_core.jpg)
> ![GPU core](../../images/gpu_core.svg)

Given the differences across GPUs, we need an IR to describe how the program maps against the difference resources. MLIR provides a generic `gpu` dialect for this:

```
gpu.launch
    blocks(%bx, %by, %bz)
    in (%grid_x = %c4, %grid_y = %c4, %grid_z = %c1)
    threads(%tx, %ty, %tz)
    in (%block_x = %c32, %block_y = %c4, %block_z = %c1) {

    // Each thread processes a portion of the output matrix.

    %i = arith.addi
        (arith.muli %bx, %block_x),
        %tx : index

    %j = arith.addi
        (arith.muli %by, %block_y),
        %ty : index

    // Computation goes here.

    gpu.terminator
}
```

*A conceptual GPU kernel launch in `gpu`.*

> **[GPU Glossary](https://modal.com/gpu-glossary)** - *Modal*
>
> Modal have a much more readable overview on NVIDIA GPU architecture and programming.

---

## Taste & Frameworks

I hated studying computer systems in university. The exams and ideas had a lot of arithmetic and memorisation, but I always preferred algebra growing up.

<figure class="ozaki-figure">
  <img src="../../images/transcript.png" alt="Exam transcript exerpts" loading="lazy" />
  <figcaption><strong>Exam transcript excerpts:</strong> Ironically, I immediately went on to found a chip design company.</figcaption>
</figure>

I thought compilers would be the same, but as you can hopefully see, I was completely wrong. This sort of work is right up my alley.

The standout feature for me is the pseudo-polyhedral aspect of MLIR.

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
