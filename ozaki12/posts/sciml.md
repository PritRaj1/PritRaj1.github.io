---
title: "2.0. AI is NOTHING without Bias (unfinished)"
slug: "inductive-bias"
date: "2026-12-28"
summary: "Intro to scientific machine learning and inductive bias."
---

**WORK IN PROGRESS**

# The OZAKI¹² Way

[Last issue:](./slop-of-scaling.html) we covered the core arguments for standardisation and scaling.

While the issue was Transformer-focused, we barely even touched the Attention mechanism itself - how and why it works so well for a wide variety of data modalities when trained with enough data.

We're fixing that today, and introducing the notion of ***inductive bias.***

The Transformer's building blocks have been studied in depth by much more qualified people - usually as it relates to natural language and the doctrine of linear algebra.

> **[A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html)** - *Nelson Elhage∗†*
>
> Early teachings from the mechanistic interpretability community on the nature of a Transformer's building blocks, using standard constructs from linear algebra, (which underpins most, if not all, of computer science)

Instead, OZAKI¹² subscribes to an alternative philosophy more typical of *old-skool engineering*.

Rather than disregarding centuries worth of accumulated human knowledge with uninformed neural networks, we embed/reuse that knowledge where possible and aim to expand the stockpile for others.

This is the direct opposite philosophy to the *Bitter Lesson*, but it's non-negotiable. Not ever relationship can be discovered by data-driven methods alone.

> **[When is a System Discoverable from Data?](https://arxiv.org/abs/2511.08860)** - *Zakhar Shumaylov∗†*
>
> This paper proves that chaos is a requirement for identifying the governing equations of a dynamical system from trajectory data alone.
>
> Many failures in symbolic regression and learned differential equations are flaws in the problem setup, not choices in optimizer or model architecture. To build reliable surrogates for stable or conservative systems, we can't rely on data alone.
>
> Inductive biases, symmetries, or sparse/restricted function libraries are non-negotiable.

So this is it - what the frontier chooses to ignore. This issue covers:

1. The motivation for Scientfic Machine Learning (SciML) and what inductive biases are
2. The Neural Operator kernel as a framework for choosing inductive bias and where Attention fails
3. Real examples in materials and fluids, where the correct inductive biases absolutely outperform the standard AI toolkit, (CNNs and Attention)

---

## Scientific Machine Learning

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

Inductive biases and ***representation*** is the game that OZAKI¹² plays.

Below are some specific examples to prove how powerful inductive bias is.

> This is where Attention fails. Code attached.

---

## Neural Operators

*Inductive bias for the physical world*

Where standard neural networks map between fixed discretisations, $\mathbb{R}^n \to \mathbb{R}^m$, Neural Operators [(Kovachki et al., 2021)](https://arxiv.org/abs/210.08481) map between *infinite-dimensional function spaces:*

$$
\mathcal{A}(D; \mathbb{R}^{d_a})\to \mathcal{U}(D; \mathbb{R}^{d_u})
$$

Discretisation, $D$, is a lossy sampling detail of the input function. And trained at one resolution, neural operators can still generalise to others:

TODO: zero-shot super-res

This is better suited to physical modeling given that the natural world is field-valued with multiple degrees of freedom at each point in space-time:

TODO: ODE vs PDE and function spaces

If you apply a time-varying strain $\epsilon(x, t)$ to a viscoelastic composite, it won't respond with a pointwise stress value or vector. It responds with a stress field, $\sigma(x, t)$

> Caveat: neural operators don't yet match the fidelity of numerical solvers, (FEM, FVM, spectral methods, etc.), on most benchmarks. They trade accuracy for speed and discretisation invariance.

---

### Integral Kernel Operator

A neural-operator layer has the form

$$
v_{t+1}(x) = \sigma\!\left(W v_t(x) + (\mathcal{K} v_t)(x) + b\right)
$$

where the integral kernel operator (IKO) is

$$
(\mathcal{K} v_t)(x) = \int_D \kappa_\theta(x, y)\, v_t(y)\, dy.
$$

The IKO is the only nonlocal piece of the layer, capturing how different points in space-time relate to one another. Every architecture in the family is a choice of how to parametrise $\kappa_\theta$. For example:

| Operator | Kernel | Inductive Bias |
| --- | --- | --- |
| **CNN** | $\kappa_\theta(x, y) = \kappa_\theta(x - y)$ on a small neighbourhood; $O(k^d)$ parameters for a stencil of size $k$ in $d$ dimensions. | *Translation-equivariant, compactly supported, weights shared across $x$.* Fails when the true kernel is global or anisotropic. |
| **FNO** | $\kappa(x - y)$ with global support; spectral convolution $(\mathcal{K} v)(x) = \mathcal{F}^{-1}\!\left(R_\theta \cdot \mathcal{F}(v)\right)(x)$ with learnable weights $R_\theta$ on a finite set of modes. | *Fourier Neural Operator [(Li et al., 2020).](https://arxiv.org/abs/2010.08895)* Translation-invariant. Biased toward low-frequency dynamics. |
| **Attn** | $\kappa(x, y; v) = \mathrm{softmax}\!\left(q(v(x)) \cdot k(v(y)) / \sqrt{d_k}\right)$ via learned projections $q, k, V$ | *Entirely data-dependent, learned per pair, no sharing [(Cao, 2021).](https://arxiv.org/abs/2105.14995)* Relies heavily on observational biases and relays information between tokens. |

---

### The Mechanics of Language

Transformers and attention have sequence length dimension (temporal) and an embedding dimension (spatial). Almost like a discretised 2D field.

Self-attention can be viewed as a specific application of the IKO at a specific discretisation, $(\mathcal{K} v)(x) = \int \kappa(x, y)\, v(y)\, dy$, applied along the sequence axis. So the same operator learning maths applies to natural language and Transformers as it does below with viscoelastic materials, Darcy flows, and other PDE systems.

Which raises a question:

> *If the same framework fits viscoplastic mechanics, fluid flow, and natural language, is language itself a (very complicated) system of PDEs?*

I strongly suspect yes, and there is maybe a better (continuous) representation for natural language somewhere out there in the void:

> **CoBit [(Batzolis et al., 2026)](https://openreview.net/forum?id=5aR4IWuAmu)**
>
> Here's an interesting example with Continuous Diffusion Modelling. Still a Transformer, but not Autoregressive. A continuous, non-discrete state space might give rise to a better representation for natural language.

It's a burning, existential question that needs asking: what exactly are the secrets of natural language?

Denying that curiosity is accepting that at some scale and with some specifics (e.g. decoder-only, autoregressive), the Transformer architecture is enough to replicate spoken word and all of its nuance without questioning why.

**Is that something we're willing to accept?**

---

### Where Attention Fails

If you know the family of PDEs your data comes from, a model with the correct inductive biases outperforms on:

- **parameter and data efficiency** - less storage and training required
- **generalisation** - encoded info (translation, time-reversal, conservation) holds beyond the training distribution
- **explainability and discoverability** - confident the model is able to discover the relationships you're targeting
- **cost** - FFT is $O(N \log N)$, truncated graph kernel is $O(N k)$, but Attention is $O(N^2)$ in sequence length

---

### 1D Three-Phase Viscoelastic Composite

> **[Viscoplastic Sequence Models](https://github.com/PritRaj1/visco-seq)** - *PritRaj1*
>
> GitHub repo for Transformer vs Neural Operator on 1D unit cell problem with a viscoelastic constitutive relation.

A 1D unit cell of a composite made from three materials, subject to a cyclic strain. Each phase has its own Young's modulus $E(x)$ and viscosity $v(x)$, so both are piecewise-constant across the three phases. The constitutive law below couples the stress field $\sigma(x, t)$ to the strain field $\epsilon(x, t)$ and the rate of displacement $\partial u/\partial t$.

Goal: models have to learn the operator $\epsilon(\cdot, t) \to \sigma(\cdot, t)$ rolled forward in time.

$$
\sigma(x, t) = E(x)\, \epsilon(x, t) + v(x)\, \partial u(x, t) / \partial t
$$

> **Transformer vs. RNO**
>
> Transformer (4,257,391 params, 8.2 min/run) vs. RNO (39 params + PDE/time-series bias, 6.9 min/run).
>
> ![Transformer prediction on viscoelastic stress](../../images/Transformer_visco_prediction.gif)
> ![RNO prediction on viscoelastic stress field](../../images/RNO_visco_prediction.gif)

4,257,391 versus 39 parameters, a **109,164x ratio** between them. Same amount of data, same amount of tuning, both fit the data. The Recurrent Neural Operator wins by carrying two biases Attention has to learn:

1. **PDE bias** - it's a neural operator.
2. **time-series bias** - the same kernel/weights are reused every timestep (Markov assumption). Attention has to otherwise learn this from the context/input sequence alone.

---

### 2D Darcy Flow on the Unit Box

> **[2D Darcy Flow Models](https://github.com/PritRaj1/darcy-cnn)** - *PritRaj1*
>
> GitHub repo for CNN vs FNO on 2D Darcy Flow problem.

Fluid pressing through a porous medium, 2D on the unit box. The permeability $a(x)$ is a heterogeneous random field, forcing $f(x)$ is constant. The Darcy PDE below gives the pressure field $u(x)$ for any permeability sample.

Goal: models have to learn the operator $a \to u$.

**No iterative PDE solver at inference time, just a single forward pass!**

People think AI is unsustainable, but these neural operators are a potential replacement for the slow, iterative solvers running on today's HPCs.

$$
-\nabla \cdot (a(x)\, \nabla u(x)) = f(x), \; x \in (0, 1)^2
$$

<figure class="ozaki-figure-side">
  <img src="../../images/MLP CNN_prediction.gif" alt="MLP + CNN prediction on Darcy flow" loading="lazy" />
  <figcaption><strong>MLP + CNN:</strong> 5,982,121 params (bias-free baseline, locality only).</figcaption>
</figure>

<figure class="ozaki-figure-side">
  <img src="../../images/KAN CNN_prediction.gif" alt="Wavelet KAN + CNN prediction on Darcy flow" loading="lazy" />
  <figcaption><strong>wavKAN + CNN:</strong> 35,919 params + wavelet bias.</figcaption>
</figure>

<figure class="ozaki-figure-side">
  <img src="../../images/MLP FNO_prediction.gif" alt="MLP + FNO prediction on Darcy flow" loading="lazy" />
  <figcaption><strong>MLP + FNO:</strong> 4,667,665 params + spectral bias.</figcaption>
</figure>

MLP + CNN at 6M is the bias-free baseline, locality only. MLP + FNO at 4.7M is the best fit. Its spectral prior on the IKO matches the elliptic PDE's smooth solution structure.

wavKAN + CNN at 35,919 parameters, **166x smaller** than the baseline, gets close to FNO by parametrising the univariate activations as wavelets [(Bozorgasl et al., 2024)](https://arxiv.org/abs/2405.12832). Wavelets are local in both space and frequency, so they resolve features in permeability without spreading them across many modes. Slightly worse fit than FNO, much better params-per-fidelity ratio.

---

## On the Scalability of Attention

So, we once again covered my arguments against the thinking standardisation presented [last time,](./slop-of-scaling.html) with code/projects to evidence my obstinance. To reiterate, with abundant data and unknown structure, more compute is better than more research into bespoke architectures, especially when they're difficult to parallelise.

> You want to be greedy with your hardware usage, not your time spent.

Attention is highly data-parallel and versatile. It's matmul-heavy and scales on existing hardware. The recurrent neural operator is sequential (it only outperformed on wall-clock in the above project because the scale was small).

However, there's a difference between scaling a system and understanding one. I'd rather embed the secrets of natural language, the dynamics of protein folding, and the geometry of intelligence into a model than start from scratch and arrive at a worse understanding.

We can't always increase the amount of data we have, but we can certainly increase the amount of knowledge we have using data-driven means. This is how we move up the y-axis in that first figure, commonly referred to as *scientific discovery*.

***असतो मा सद्गमय***

**- OZAKI¹²**
