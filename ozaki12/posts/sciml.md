---
title: "AI is NOTHING without Bias (unfinished)"
slug: "inductive-bias"
date: "2026-12-10"
summary: "Into to scientific machine learning and inductive bias."
---

**WORK IN PROGRESS**

### Representation First

*The OZAKI¹² approach to AI*

Last issue: we covered the core arguments for standardisation and scaling.

While the issue was Transformer-focused, we barely even touched the Attention mechanism itself - how and why it works so well for a wide variety of data modalities when trained with enough data.

We're fixing that today!

The Transformer's building blocks have been studied in depth by much more qualified people - usually as it relates to natural language and the doctrine of linear algebra.

> **[A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html)** - *Nelson Elhage∗†*
>
> Early teachings from the mechanistic interpretability community on the nature of a Transformer's building blocks, using standard constructs from linear algebra, (which underpins most, if not all, of computer science)

Instead, OZAKI¹² subscribes to an alternative philosophy more typical of ***old-skool engineering***. We'll be approaching computational methods from a perspective that's more tuned for ***Real and Functional Analysis,*** instead of numerics and matrices***.***

This is a stricter, more rigorous toolkit that's usually applied at the edge of science and academia, where the incompleteness of school-boy maths does more harm than good.

It's not usually covered as a module in undergraduate engineering, (at least where I'm from), but once you open the door, there's no going back. We'll avoid written maths as much as possible in the OZAKI¹² newsletter, but my taste in algorithms is generally informed by Analysis, so it would be wrong to not mention it.

*You don't need to study Analysis to read OZAKI¹², but if you want the complete picture on what we know about our universe, you'll have to do the proofs yourself! The best books for self-study are debated, but I'm personally learning with:*

- *[Tao's Analysis I/II](https://teorth.github.io/tao-web/analysis-i.html) - comprehensive and complete, covering everything starting from the axioms and how to approach mathematical proofs and reasoning*
- *[Lebedev's Functional Analysis](https://www.abebooks.com/products/isbn/9780792338499?ref_=pd_detail-1-d_0) - applied to structural mechanics and materials, with worked PDE and conservation law examples, and bonus philosophical excerpts related to key results and their implications*

With that out of the way, let's unpack the core problem that industry likes to ignore.

---

### Scientific Machine Learning

*Attention is all you need?*

On my ***'axes of big big problems'***, we have two resources at our disposal to model said problems: acquired human knowledge, and acquired data:

<style>
  .ml-plot-container {
    width: 100%;
    max-width: 420px;
    margin: 2rem auto;
  }

  .ml-plot {
    display: block;
    width: 100%;
    height: auto;
    overflow: visible;
  }

  .ml-plot .ax {
    stroke: currentColor;
    stroke-width: 1;
    fill: none;
  }

  .ml-plot .ax-arr {
    fill: currentColor;
  }

  .ml-plot .ax-label {
    fill: currentColor;
    font-size: 10px;
    opacity: 0.7;
  }

  .ml-plot .pt {
    fill: #39ff14;
  }

  .ml-plot .pt-name {
    fill: currentColor;
    font-size: 9px;
    font-weight: 600;
  }

  .ml-plot .pt-ex {
    fill: currentColor;
    font-size: 8px;
    opacity: 0.65;
  }
</style>

<figure class="ml-plot-container">
  <svg
    class="ml-plot"
    viewBox="0 0 280 200"
    xmlns="[http://www.w3.org/2000/svg](http://www.w3.org/2000/svg)"
    role="img"
    aria-label="Knowledge versus data: physics-based models, scientific ML, and LLMs"
  >
    <defs>
      <marker
        id="ml-arrow"
        viewBox="0 0 10 10"
        refX="9"
        refY="5"
        markerWidth="5"
        markerHeight="5"
        orient="auto"
      >
        <path d="M0,0 L10,5 L0,10 z" class="ax-arr" />
      </marker>
    </defs>

    <line
      x1="28" y1="175"
      x2="265" y2="175"
      class="ax"
      marker-end="url(#ml-arrow)"
    />

    <line
      x1="28" y1="175"
      x2="28" y2="12"
      class="ax"
      marker-end="url(#ml-arrow)"
    />

    <text x="146" y="193" text-anchor="middle" class="ax-label">
      data
    </text>

    <text
      x="12" y="95"
      text-anchor="middle"
      class="ax-label"
      transform="rotate(-90 12 95)"
    >
      knowledge
    </text>

    <circle cx="55" cy="32" r="3" class="pt" />

    <text x="62" y="35" class="pt-name">
      F = ma, Maxwell's eqs
    </text>

    <text x="62" y="48" class="pt-ex">
      closed-form, no data needed
    </text>

    <circle cx="138" cy="98" r="3" class="pt" />

    <text x="145" y="101" class="pt-name">
      scientific ML
    </text>

    <text x="145" y="114" class="pt-ex">
      fluids, materials,
    </text>

    <text x="145" y="126" class="pt-ex">
      drug discovery
    </text>

    <circle cx="232" cy="160" r="3" class="pt" />

    <text x="226" y="147" text-anchor="end" class="pt-name">
      LLMs, image models
    </text>

    <text x="226" y="159" text-anchor="end" class="pt-ex">
      internet-scale data, no priors
    </text>
  </svg>
</figure>

LLMs pick up natural language without anyone writing down the dynamics of speech. This is generally the point of deep learning as an endeavour, compensating for a lack of knowledge with nearly unlimited (potentially web-scale) data.

The opposite end of the axes is for known relationships and equations. Numerical solvers, which evolve closed-form equations starting from some set of initial conditions. These are often more established, explainable/transparent, accurate, and generalisable.(\*)

> Newtonian mechanics get you to the Moon and back 🚀

*(\*) Although they're typically slower due to being iterative. Neural networks are highly parallelisable, and you want to be greedy with your hardware usage, not your time spent. But in this case, the economics of science make you more focused on guarantees than speed - you can't afford to be wrong or inaccurate.*

However, the vast majority of scientific phenomena lives somewhere in the middle. Partial knowledge, partial data, (obtained via lab setups, physical surrogates, sensors, expensive sims, etc.). Embedding that partial knowledge into a neural network is scientific machine learning, and it's non-negotiable when optimising for:

- parameter and data efficiency
- explainability and discoverability
- accuracy and guarantee
- generalisation
- cost

So when we talk *bias* in the context of OZAKI¹², unless otherwise stated, we're typically dealing in:

1. Observational biases - training examples
2. Learning biases - knowledge embedded through a training criterion
3. Inductive biases - knowledge embedded through model architecture

Learning biases are typically crafted by domain experts, (which I am not).

Physics-informed neural networks [(Raissi et al., 2017)](https://arxiv.org/abs/1711.10561) are the canonical example, incorporating learning biases through additional physics-based losses beyond the otherwise 'data-mismatch-only' training criterion (e.g. l2 error). These are guided by the differential equations governing the system, (which high-performance autodifferentation (AD) libraries make computationally tractable; e.g., jax.grad).

Inductive biases and***representation*** is the game that OZAKI¹² plays.

Below are some specific examples to prove how powerful inductive bias is.

> This is where Attention fails. Code attached.

---

### Neural Operators

*Inductive bias for the physical world*

Where standard neural networks map between fixed discretisations, $\mathbb{R}^n \to \mathbb{R}^m$, neural operators [(arXiv 2108.08481)](https://arxiv.org/abs/210.08481) map between *infinite-dimensional function spaces:*

$$
\mathcal{A}(D; \mathbb{R}^{d_a})\to \mathcal{U}(D; \mathbb{R}^{d_u})
$$

Discretisation, $D$, is a lossy sampling detail of the input function. And trained at one resolution, neural operators can still generalise to others:

TODO: zero-shot super-res

This is better suited to physical modeling given that the natural world is field-valued with multiple degrees of freedom at each point in space-time:

TODO: ODE vs PDE and function spaces

If you apply a time-varying strain $\epsilon(x, t)$ to a viscoelastic composite, it won't respond with a pointwise stress value or vector. It responds with a stress field, $\sigma(x, t)$

> Caveat: neural operators don't yet match the fidelity of numerical solvers, (FEM, FVM, spectral methods, etc.), on most benchmarks. They trade accuracy for speed and discretisation invariance.
