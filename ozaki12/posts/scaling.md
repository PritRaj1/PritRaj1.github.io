---
title: "The slop of scaling"
slug: "slop-of-scaling"
date: "2026-12-01"
summary: "Key arguments against our bespoke approach to AI as members of the OZAKI¹² initiative, covering standardisation, scaling, and hardware."
---

Before diving into more technically advanced ideas, it's worth covering the key arguments ***against*** our approach to AI as members of the OZAKI¹² initiative.

This issue will present the following arguments:

1. Scaling is formulaic, both in terms of the Transformer model itself and the hardware accelerators backing it.
2. Scaling is useful, R&D is time-consuming. Over years, scaling has outpaced innovation because corporations have more cash than moxy.
3. OZAKI¹² is pushing for a different approach - identifying the best representation per data modality, both in terms of hardware and inductive bias, whilst retaining ease-of-use, hardware-scalability, and competitive performance.

---

### Algorithm standardisation

In recent history, the key approach to improving fidelity in AI has been scaling the Transformer architecture. The Transformer model's components, in particular the Attention mechanism [(Vaswani et al., 2017)](https://arxiv.org/abs/1706.03762), are highly data-parallel and versatile when fed enough data.

You might have read the seminal work by OpenAI, [scaling laws,](https://arxiv.org/abs/2001.08361) which transformed deep learning from a trial-and-error, honed research craft into a **slop sprint science.**

Specifically, scaling laws revealed a smooth power-law relationship between:

* transformer model size
* dataset size
* compute budget

Scaling a standardised, well-established model is much easier than hand-crafting bespoke alternatives, especially when they're difficult to parallelise. It's more efficient to scale highly-parallel algorithms on more hardware, than give iterative ones, (like recurrent neural networks or numerical solvers), more time to run.

Scaling laws allow you to:

* maximise utilisation for the hardware you've already spent capex on
* scale in a formulaic way by buying more of the latest + greatest chips
* prove to creditors that there's an end goal to all this 💩

> **Greedy with your hardware usage. Not time spent.**
>
> The Chinchilla scaling laws [(Hoffman et al., 2022)](https://arxiv.org/abs/2203.15556) present training loss curves over FLOP budgets for a sweep of model sizes, carving out a clear compute-optimal frontier.
>
> ![Chinchilla scaling laws](../../images/chinchilla.png)

---

### Hardware standardisation

We'll cover Attention more in the next issue, but the most important point for scaling is that all Transformer components are *matmul-heavy,* which is standard to scale on existing chip architectures.

> Matrix multiplication is >90% of the FLOPS for training large models

New chips are almost always designed around something known as the systolic array architecture, (e.g. NVIDIA Tensor Cores, Google TPU MXUs). This is a grid of processing elements (PEs) that perform the individual multiply-accumulate (MAC) operations that make up a matrix multiplication.

Since the systolic array is theoretically designed to achieve near peak throughput on matrix multiplication, there's little room to innovate on logic. It's well established and boring compared to the more bespoke hardware engineering you might see in the wild, (e.g. for high-frequency trading).

The optimisations available for general-purpose AI accelerators are difficult to argue on, and typically come down to known trade-offs in targetted workload type, (examples can be found in this [2017 tutorial](https://arxiv.org/abs/1703.09039)).

So scaling general-purpose AI chips is about:

* **Compute scaling:** packing more systolic arrays onto a single piece of silicon, (typically with transistor density)
* **On-chip memory scaling:** More SRAM to keep intermediates (e.g. partially-finished sums, 'pre-fused' output tiles) close to compute and minimise movement
* **Off-chip memory scaling:** More HBM capacity and bandwidth to feed the chip from larger off-die DRAM, (since weights, activations, KV caches are generally too large for SRAM)
* **Interconnect scaling:** lower latency between chips to improve the economics of cluster scaling vs transistor scaling, (chips can talk to each other almost as if they were packed on the same die using optics with high signal integrity)

> Even the dataflow of a systolic array is practically standardised 👇

> **Weight Stationary [(eevaain, 2023)](https://github.com/eevaain/tiny-tpu-old)**
>
> Weights are preloaded and held inside the processing elements (PEs), while input activations are streamed through for multiply-accumulate.
>
> Weight stationary is typically optimal for the matrix sizes used in deep learning.
>
> It minimises data movement and requires half the input bandwidth of *output stationary -* since that requires both the weights and activations to be streamed in, while output elements/partial sums are accumulated in-place, then drained from the array.
>
> ![Systolic array dataflow](../../images/systolic.gif)

---

### Compiler Standardisation

To understand the amount of complexity that gets sidestepped by standardising the algorithm and hardware that you're using, it's worth reading my [walkthrough of a typical general-purpose compiler lowering path](./compiler-walkthrough.html).

It gets complicated quickly, feel free to skim, but show-and-tell is the best way to outline the trade-offs that comes from platforming R&D vs standard models with your compiler.

> *If you know beforehand that your program just uses [Transformer inference](https://jax-ml.github.io/scaling-book/inference/?trk=public_post_comment-text#what-do-we-actually-want-to-optimize), how versatile does your compiler need to be?*

---

### Thinking standardisation

This is generally the dominant belief in AI.

General-purpose, compute-scalable methods consistently outperform human-designed, domain-specific rules over time:

* **[Bitter lesson - Wikipedia](https://en.wikipedia.org/wiki/Bitter_lesson)** - *The Bitter Lesson: Richard Sutton arguing for general-purpose methods like search.*

It makes logical and economic sense to avoid devoting resources to problems that might get solved by scale alone. In fact, many of the emergent capabilities in LLMs can't even manifest without scale.

<figure class="video-embed">
  <div class="video-frame">
    <iframe
      src="https://www.youtube-nocookie.com/embed/dbo3kNKPaUA?start=2744"
      title="Large Language Models (in 2023) - Hyung Won Chung"
      loading="lazy"
      referrerpolicy="strict-origin-when-cross-origin"
      allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
      allowfullscreen
    ></iframe>
  </div>
  <figcaption>
    <strong>44:58-49:01:</strong> OpenAI researcher
    <a href="https://hwchung2.github.io/">Hyung Won Chung</a> wraps up his 2023 state of LLMs
    talk by summarising how AI has steadily replaced engineered components with learned ones -
    embracing Richard Sutton's "Bitter Lesson".
  </figcaption>
</figure>

---

### So why is OZAKI¹² doing things different?

I take the following issues with the bitter lesson:

1. The bitter lesson is drawn from domains with effectively unlimited data, (language, vision, games with simulators).
2. The complexity of scientific phenomena is such that underlying relationships aren't always discoverable by data-driven methods alone.
3. There's a difference between scaling a system and understanding one. I'd rather embed the secrets of natural language, the dynamics of protein folding, and the geometry of intelligence into a model than start from scratch and arrive at a worse understanding.
4. We can't always increase the amount of data that we have, but we can certainly increase the amount of knowledge we have using data-driven means. This is called scientific discovery.
5. Denying our curiosity around representation is accepting that at some scale and with some specifics (e.g. decoder-only), the Transformer architecture is enough to replicate spoken word and all of its nuance without questioning why.

> Is that something you're willing to accept?

I have no credibility to waste anyway.

On with the pursuit.

# - OZAKI¹²

<figure class="ozaki-figure">
  <img src="../../images/x-post.png" alt="Richard Sutton X post" loading="lazy" />
  <figcaption><strong>Interestingly enough:</strong> a recent tweet might suggest that Richard Sutton no longer subscribes to the "Bitter Lesson" at the time of writing. Even a guy like Sutton is unable to predict trends in machine learning, so anyone else that confidently claims to know what AI looks like in a few years is on a bandwagon to nowhere.</figcaption>
</figure>
