---
title: 3.0. Inductive bias in the Central Nervous System (unfinished)
date: 2026-12-29
slug: neuromorphic-robots
summary: 2-4 neurons replace what an entire neural network and millions of training examples still struggle to reproduce. Rhythm doesn't need to be learned. It's in our wiring.
---

[Previously,](./inductive-bias.html) we covered where Attention fails, using my computational mechanics projects as evidence. This time, we continue the argument for inductive bias - evidencing it with my neuromorphic robots project.

Whilst I admit *my biases*, the use of bias/priors is immediately apparent and evidenced in biological intelligence, (which nature has perfectly engineered in a way that we still struggle to replicate).

Biological intelligence comes in levels.

Low-level control is handled by simple circuits in the central nervous system called central pattern generators (CPGs). These use physical structure to produce unconscious, rhythmic signals for walking, flying, and swimming, leaving brain capacity for higher-level coordination and decision making.

> **No fancy algorithms.**

You don't need reasoning to walk.

---

# Neuromorphic Robots

> [Poster](../../docs/conference_poster.pdf) · [GitHub](https://github.com/Cambridge-Control-Lab/QuadBot-NeuroMorphic) · [MATLAB File Exchange](https://uk.mathworks.com/matlabcentral/fileexchange/135517-quadbot-neuromorphic)
>
> Spider-leg and dog-leg neuromorphic quadrupeds.
>
> ![Synapider](../../images/Synapider.jpg)
> ![NeuroPup](../../images/NeuroPup.jpg)

## Mechanical Build

### Good Mechanics

The default in machine learning is to reach for data, but old-school engineers first look for mechanical, analogue, or physically-informed solutions because they are simpler, more reliable, and cheaper.

> **Good mechanics compensates for bad software. Software will never compensate for bad mechanics.**

Statistical models work better with task-specific priors. Engineering systems are the same. Bake structure into the mechanism and the control loop has less work to do. There are no controllers in any of these clips:

<figure class="video-embed">
  <div class="video-frame">
    <iframe
      src="https://www.youtube-nocookie.com/embed/pwglOlD7e0M"
      title="Crossing gaps with LEGO"
      loading="lazy"
      referrerpolicy="strict-origin-when-cross-origin"
      allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
      allowfullscreen
    ></iframe>
  </div>
  <figcaption><strong>Crossing gaps with LEGO:</strong> <a href="https://www.youtube.com/@BrickExperimentChannel">Brick Experiment Channel</a>.</figcaption>
</figure>

<figure class="video-embed">
  <div class="video-frame">
    <iframe
      src="https://www.youtube-nocookie.com/embed/MwHHErfX9hI"
      title="Climbing obstacles with LEGO"
      loading="lazy"
      referrerpolicy="strict-origin-when-cross-origin"
      allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
      allowfullscreen
    ></iframe>
  </div>
  <figcaption><strong>Climbing obstacles with LEGO:</strong> Brick Experiment Channel (BEC).</figcaption>
</figure>

<figure class="video-embed">
  <div class="video-frame">
    <iframe
      src="https://www.youtube-nocookie.com/embed/zfkCWmBtuMA"
      title="Base isolation"
      loading="lazy"
      referrerpolicy="strict-origin-when-cross-origin"
      allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
      allowfullscreen
    ></iframe>
  </div>
  <figcaption><strong>Passive base isolation:</strong> <a href="https://www.youtube.com/@insidetoyamajapan5497">Inside Toyama Japan</a>.</figcaption>
</figure>

The mechanics does the work that a controller would otherwise be asked to do.

So before even considering the best algorithm for the job, it's important to make the physical build bullet-proof and defensible.

Here's how I approached it with biomimicry 👇

### Biomechanics and D-o-F

Nature reflects this *mechanics-first* philosophy in everything - no part of an organism has been designed in isolation. To design quadrupeds for my project, two distinct movement patterns were established using ideas from animals with different degrees-of-freedom in their limbs:

> **Early prototypes**
>
> Dog-leg (joints + elastic band, like a muscle) and spider-leg (one motor, one joint).
>
> ![Joints-only dog-leg prototype, no motors yet, moved by hand](../../images/prototype.gif)
> ![Single-motor spider-leg prototype](../../images/another_proto.gif)

The dog leg featured two antagonistic joints (later replaced by motors) joined by an elastic band acting as a tendon. Joints rotating together swung the leg, rotating against each other extended/contracted it.

The "spider" leg was just a motorised stick :P

### Mechanical strength and forces

The motors alone could not carry the chassis and payload:

<figure class="ozaki-figure">
  <video src="../../images/breakage.mp4" controls muted playsinline preload="metadata"></video>
  <figcaption><strong>Early iteration snapping under load:</strong> I broke my leg. Pain becomes the next reinforcement 💪</figcaption>
</figure>

No matter what algorithm is incorporated, this is a pen-and-paper problem.

I applied these classic fixes:

<figure class="ozaki-figure-side">
  <img src="../../images/use_gears.gif" alt="Gear train multiplying motor torque" loading="lazy" />
  <figcaption><strong>Gear ratios:</strong> Torque multiplication under payload. Approx 3x force multiplication!</figcaption>
</figure>

<figure class="ozaki-figure-side">
  <img src="../../images/support_axles.gif" alt="Pillow-block brackets supporting axles on both sides" loading="lazy" />
  <figcaption><strong>Double-side axle support:</strong> These cantilevered axles were replaced. Cantilevered axles bend, slip, and chew through their support. </figcaption>
</figure>

<figure class="ozaki-figure-side">
  <img src="../../images/dog_cap.gif" alt="Joint with both sides supported" loading="lazy" />
  <figcaption><strong>Joint reinforcement:</strong> Axles were upgraded and supported in two places, not one. Legs were tuned for shear and laser-cut narrow where moments were large.</figcaption>
</figure>

<figure class="ozaki-figure-side">
  <img src="../../images/3D_print.gif" alt="3D-printed axle housing" loading="lazy" />
  <figcaption><strong>3D-printed housings:</strong> Hold axles in alignment and support them in-place.</figcaption>
</figure>

A working locomotive solution can only be arrived at *after* perfecting these mechanics. It should be verified that the design can:

1. Stand up from sitting
2. Remain standing under payload
3. Remain standing under crazy jumping person

### Final legs

> **Final Legs**
>
> ![Synapider leg, final design](../../images/spider_leg.jpg)
> ![NeuroPup leg, final design](../../images/dog_leg.jpg)

With the above ready, we finally get the honour of moving on to software.

## The Locomotion Problem

### Control is Difficult

Legs are nonlinear, contact dynamics are discontinuous, and the controller has to handle disturbances in real time. All on frequency-limited hardware!

There are a couple examples on how it can be modeled:

| Approach | Expansion | Trade-offs |
|---|---|---|
| **JEPA** | world models | Data-heavy. Millions of frames to fit encoder + predictor + policy. Three networks at inference. Latent state opaque, errors compound on long horizons. No inductive bias for periodicity. |
| **MPC** | model predictive control | Compute-heavy, solves an optimization problem at every control cycle. Real-time only with an accurate $f$, a short horizon, and warm-starts. Can be brittle and model-mismatched. |
| **CPGs** | central pattern generators | Structure-heavy. Rhythm lives in an ODE with a few analog parameters. No learning, no online optimisation. Robust by limit-cycle attraction. |

### Above the locomotion layer

Above the locomotion layer sits high-level intent and decision-making, the policy that chooses what to do: "walk to the door", "pick up the cup".

Outside biology, Vision-Language-Action models (VLA) are the frontier. Take a pre-trained vision-language model (VLM), already grounded in objects, scenes, and language through web-scale pretraining, and co-fine-tune it to emit robot actions. The model inherits the VLM's world knowledge without more pretraining. Examples include:

* **$\pi_0$** - Physical Intelligence ([arXiv 2410.24164](https://arxiv.org/abs/2410.24164)): A pre-trained VLM paired with a flow-matching generative model to produce motor control. At inference, the flow matching vector field is integrated over ~10 Euler steps to produce an action chunk (a sequence of 50 future motor commands, i.e., 1 second of continuous control at 50 Hz) for dexterous bimanual manipulation end-to-end.
* **Helix** - Figure ([blog](https://www.figure.ai/news/helix)): A dual-system architecture pairing a slow VLM as *System-2* for high-level reasoning and a high-rate transformer as *System-1* for dexterous body control across the upper body end-to-end.

> **However:** even at the frontier, locomotion and walking gaits aren't yet controlled by VLA.

Stabilising leg joints and contact requires controllers running at hundreds of Hz, which is currently above the rate a VLM-scale model can produce (for now). Helix runs its upper body through VLA but keeps the legs on a separate low-level loop.

## Central Pattern Generators (CPGs)

Screw the learning, skip the optimisation.

Build a circuit whose dynamics *are* the gait. Central pattern generators are nature's answer to the locomotion problem. These are tiny neuronal circuits, typically in the spinal cord.

Each neuron can be modeled computationally using the *Multi-Quadratic Integrate-and-Fire (MQIF) neuron* ([arXiv 1709.06824](https://arxiv.org/abs/1709.06824)): a three-state ordinary differential equation (ODE) with a fast voltage $V$, a slow recovery variable $V_s$, an ultra-slow modulator $V_{us}$, and a hard reset on $V$:

$$
C\, \dot V \;=\; I + g_f (V - V_0)^2 - g_s (V_s - V_{s,0})^2 - g_{us} (V_{us} - V_{us,0})^2,
$$
$$
\dot V_s \;=\; (V - V_s) / \tau_s,
$$
$$
\dot V_{us} \;=\; (V - V_{us}) / \tau_{us},
$$

with reset map

$$
V > V_{th} \;\;\Longrightarrow\;\; V \leftarrow V_{reset}, \quad V_s \leftarrow V_{s,reset}, \quad V_{us} \leftarrow V_{us} + \Delta_{us}.
$$

There are other neuron models, but this one was analytically simpler to design and tune. The ODE is characterised by 3 timescales:

| Timescale | Param | Governs |
|---|---|---|
| **fast** | $\tau_V \sim C/250$ ms  | spike kinetics |
| **slow** | $\tau_s \sim 2$ ms | within-burst spike rate |
| **ultra-slow** | $\tau_{us} \sim 80$ ms | burst envelope |

On the timescale of a single spike, $V_{us}$ barely moves. It can be treated as a fixed parameter so the $(V, V_s)$ subsystem becomes 2D.

Its equilibria satisfy $\dot V = \dot V_s = 0$, so $V^{\star} = V_s^{\star}$ and

$$
g_f (V^\star - V_0)^2 = g_s (V^\star - V_{s,0})^2 + g_{us} \underbrace{(V_{us} - V_{us,0})^2}_{O(V_{us}^2)} - I.
$$

The second term grows quadratically in $V_{us}$, so the flow of $(V, V_s)$ flips with $V_{us}$.

Bursting is characterised as:

| Phase | Behaviour |
|---|---|
| $V_{us} \approx V_{us,0}$ | right-hand side is small, the equilibrium is unstable and the 2D flow is a **tonic-spiking limit cycle** |
| $V_{us}$ far from $V_{us,0}$ | right-hand side dominates the depolarising drive, yielding a stable equilibrium, so the 2D flow **rests** |

At the critical value $V_{us}^{\star}$, the equilibrium loses stability and a small oscillation appears in its place. That switch is a **Hopf bifurcation** (the means by which an ODE flips from resting at a fixed point to orbiting a limit cycle as a state variable crosses some critical value). $V_{us}$ slowly traverses $V_{us}^{\star}$ in both directions, and that's what creates bursts.

<svg
  class="flow-figure"
  viewBox="0 0 560 220"
  xmlns="<http://www.w3.org/2000/svg>"
  role="img"
  aria-label="V_us as a function of time: stair-step climb during a burst, exponential decay during quiet, threshold V_us-star marked as a dashed line"
>
  <line x1="40" y1="180" x2="540" y2="180" class="edge" />
  <text x="540" y="200" text-anchor="end" class="box-sub">time</text>
  <text x="40" y="20" text-anchor="middle" class="box-sub">V_us</text>

  <line x1="40" y1="110" x2="540" y2="110" class="threshold" />
  <text x="510" y="102" text-anchor="start" class="latent-label">V_us*</text>

  <polyline
    class="past"
    stroke-width="1.6"
    points="50,170 70,170 70,150 95,150 95,130 120,130 120,110 145,110 145,90 170,90 170,70 195,70 220,80 260,105 310,140 380,165 430,172 450,172 450,152 475,152 475,132 500,132 500,112"
  />

  <text x="78" y="162" text-anchor="start" class="note">+Δ_us</text>

  <text x="122" y="40" text-anchor="middle" class="latent-label">burst</text>
  <text x="122" y="54" text-anchor="middle" class="note">V_us climbs</text>

  <text x="312" y="40" text-anchor="middle" class="latent-label">quiet</text>
  <text x="312" y="54" text-anchor="middle" class="note">V_us decays at 1/τ_us</text>

  <text x="488" y="40" text-anchor="middle" class="latent-label">burst</text>
</svg>

Each spike kicks $V_{us}$ up by $\Delta_{us}$. After a few spikes $V_{us}$ crosses $V_{us}^{\star}$ and the fast subsystem silences. With $V$ at rest, $V_{us}$ decays back, crosses $V_{us}^{\star}$ the other way, and the next burst starts.

The closed three-dimensional loop is a **stable limit cycle** - a periodic trajectory that nearby states are attracted to. Push or disturb the neuron, the dynamics pull it back to the cycle:

> **MQIF bursting**
>
> $V(t)$ trace and $(V, V_{us})$ phase portrait showing two initial conditions converging onto the bursting limit cycle
>
> Two initial conditions, IC<sub>A</sub> (orange square, near rest) and IC<sub>B</sub> (blue square, far from the cycle), converge onto the same bursting limit cycle in the $(V, V_{us})$ plane. Parameters from [QuadBot-NeuroMorphic](https://github.com/Cambridge-Control-Lab/QuadBot-NeuroMorphic).
>
> ![Limit cycle](../../images/limit_cycle.gif)

### Half-centre CPG

A half-centre CPG is two coupled MQIF units $A$ and $B$ with inhibitory synapses.

<svg
  class="cpg-figure"
  viewBox="0 0 520 184"
  xmlns="<http://www.w3.org/2000/svg>"
  role="img"
  aria-label="Half-centre CPG diagram: two coupled MQIF units A and B with reciprocal inhibitory synapses"
>
  <defs>
    <marker
      id="cpg-inh-dot"
      viewBox="0 0 10 10"
      refX="6"
      refY="5"
      markerWidth="6"
      markerHeight="6"
      orient="auto-start-reverse"
    >
      <circle cx="5" cy="5" r="3" fill="var(--accent)" />
    </marker>
    <marker
      id="cpg-drive-arrow"
      viewBox="0 0 10 10"
      refX="8"
      refY="5"
      markerWidth="5.5"
      markerHeight="5.5"
      orient="auto"
    >
      <path d="M0,1 L9,5 L0,9 z" fill="currentColor" />
    </marker>
  </defs>

  <!-- External drive -->
  <line
    x1="28"
    y1="96"
    x2="96"
    y2="96"
    stroke="currentColor"
    stroke-width="1.5"
    marker-end="url(#cpg-drive-arrow)"
  />
  <text x="62" y="83" text-anchor="middle" fill="currentColor" font-size="11.5" opacity="0.78">
    I<tspan dy="3" font-size="8.5">ext</tspan>
  </text>

  <!-- Unit A -->
  <circle
    cx="148"
    cy="96"
    r="40"
    fill="var(--surface, #141814)"
    stroke="var(--accent)"
    stroke-width="2"
  />
  <text x="148" y="92" text-anchor="middle" fill="currentColor" font-size="15" font-weight="600">
    A
  </text>
  <text x="148" y="109" text-anchor="middle" fill="currentColor" font-size="10.5" opacity="0.72">
    MQIF
  </text>

  <!-- Unit B -->
  <circle
    cx="372"
    cy="96"
    r="40"
    fill="var(--surface, #141814)"
    stroke="var(--accent)"
    stroke-width="2"
  />
  <text x="372" y="92" text-anchor="middle" fill="currentColor" font-size="15" font-weight="600">
    B
  </text>
  <text x="372" y="109" text-anchor="middle" fill="currentColor" font-size="10.5" opacity="0.72">
    MQIF
  </text>

  <!-- A -> B inhibitory synapse -->
  <path
    d="M 183 66 Q 260 20 337 66"
    fill="none"
    stroke="var(--accent)"
    stroke-width="1.8"
    stroke-dasharray="5 3"
    marker-end="url(#cpg-inh-dot)"
  />
  <text x="260" y="25" text-anchor="middle" fill="var(--accent)" font-size="11.5">
    g<tspan dy="3" font-size="8.5">syn</tspan><tspan dy="-3"> · s</tspan><tspan dy="3" font-size="8.5">AB</tspan><tspan dy="-3"> (inhibits B)</tspan>
  </text>

  <!-- B -> A inhibitory synapse -->
  <path
    d="M 337 126 Q 260 172 183 126"
    fill="none"
    stroke="var(--accent)"
    stroke-width="1.8"
    stroke-dasharray="5 3"
    marker-end="url(#cpg-inh-dot)"
  />
  <text x="260" y="175" text-anchor="middle" fill="var(--accent)" font-size="11.5">
    g<tspan dy="3" font-size="8.5">syn</tspan><tspan dy="-3"> · s</tspan><tspan dy="3" font-size="8.5">BA</tspan><tspan dy="-3"> (inhibits A)</tspan>
  </text>
</svg>

Each synapse has a gating variable $s$ that lags pre-synaptic activity with time constant $\tau_{syn}$ and feeds back as an inhibitory current with conductance $g_{syn}$:

$$
\tau_{syn}\, \dot s_{AB} \;=\; \sigma(V_A - V_{syn}) - s_{AB}, \qquad I_B \;=\; I_{ext} - g_{syn}\, s_{AB},
$$

and symmetrically for the $B \to A$ synapse, where $\sigma$ is the sigmoid function.

When $A$ bursts, $s_{AB}$ saturates near 1 and the inhibitory current to $B$ holds it silent. Once $V_{us}$ of neuron $A$ surpasses $V_{us}^{\star}$ and bursting dies, $s_{AB}$ decays, the inhibition lifts, and $B$ fires and in turn silences $A$. The pair alternates with no external clock. This is a **half-centre CPG oscillator**.

### Phase selects gait

Four units connected like above in a directed inhibition graph give a quad-centre CPG, one neuron per leg, (this isn't a formal term in the literature):

<svg
  class="cpg-figure"
  viewBox="0 0 560 236"
  xmlns="<http://www.w3.org/2000/svg>"
  role="img"
  aria-label="Quad-centre CPG diagram: four leg oscillators FL, FR, BL, BR with inhibitory coupling and diagonal trot guides"
>
  <defs>
    <marker
      id="quad-inh-dot"
      viewBox="0 0 10 10"
      refX="6"
      refY="5"
      markerWidth="5.5"
      markerHeight="5.5"
      orient="auto-start-reverse"
    >
      <circle cx="5" cy="5" r="3.2" fill="var(--accent)" />
    </marker>
  </defs>

  <!-- Diagonal trot guides behind nodes -->
  <g stroke="currentColor" stroke-width="1.25" stroke-dasharray="2 4" opacity="0.48">
    <line x1="184" y1="90" x2="376" y2="126" />
    <line x1="376" y1="90" x2="184" y2="126" />
  </g>

  <!-- Inhibitory edges -->
  <g
    fill="none"
    stroke="var(--accent)"
    stroke-width="1.65"
    stroke-dasharray="4 3"
    marker-start="url(#quad-inh-dot)"
    marker-end="url(#quad-inh-dot)"
  >
    <line x1="196" y1="72" x2="364" y2="72" />
    <line x1="196" y1="144" x2="364" y2="144" />
    <line x1="154" y1="108" x2="154" y2="108" opacity="0" />
    <path d="M 154 106 L 154 110" opacity="0" />
    <line x1="154" y1="108" x2="154" y2="108" />
    <line x1="406" y1="108" x2="406" y2="108" />
  </g>

  <!-- Leg oscillators -->
  <g font-size="13" font-weight="600" text-anchor="middle" fill="currentColor">
    <circle cx="154" cy="72" r="30" fill="#e07a2d" fill-opacity="0.22" stroke="#e07a2d" stroke-width="2" />
    <text x="154" y="77">FL</text>

    <circle cx="406" cy="72" r="30" fill="#f2a65a" fill-opacity="0.22" stroke="#f2a65a" stroke-width="2" />
    <text x="406" y="77">FR</text>

    <circle cx="154" cy="144" r="30" fill="#7c5dfa" fill-opacity="0.22" stroke="#7c5dfa" stroke-width="2" />
    <text x="154" y="149">BL</text>

    <circle cx="406" cy="144" r="30" fill="#a78bfa" fill-opacity="0.22" stroke="#a78bfa" stroke-width="2" />
    <text x="406" y="149">BR</text>
  </g>

  <!-- Legend -->
  <circle cx="156" cy="218" r="4" fill="var(--accent)" />
  <text x="167" y="222" fill="currentColor" font-size="11" opacity="0.82">inhibitory coupling</text>
  <line x1="306" y1="218" x2="338" y2="218" stroke="currentColor" stroke-width="1.5" stroke-dasharray="2 4" opacity="0.72" />
  <text x="347" y="222" fill="currentColor" font-size="11" opacity="0.82">diagonal trot guides</text>
</svg>

The graph's adjacency matrix encodes phase relationships: which legs inhibit which, which pairs synchronise, which alternate.

Different inhibition patterns select different gaits:

<svg
  class="gait-figure"
  viewBox="0 0 720 195"
  xmlns="<http://www.w3.org/2000/svg>"
  role="img"
  aria-label="Gait timing diagrams for walk, trot, and bound, with per-leg colour coding"
>
  <text x="140" y="18" text-anchor="middle" class="panel-title">Walk</text>
  <text x="45" y="49" text-anchor="end" class="leg-label">FL</text>
  <text x="45" y="79" text-anchor="end" class="leg-label">FR</text>
  <text x="45" y="109" text-anchor="end" class="leg-label">BL</text>
  <text x="45" y="139" text-anchor="end" class="leg-label">BR</text>
  <rect class="burst burst-fl" x="55" y="38" width="85" height="14" />
  <rect class="burst burst-fr" x="140" y="68" width="85" height="14" />
  <rect class="burst burst-bl" x="97.5" y="98" width="85" height="14" />
  <rect class="burst burst-br" x="182.5" y="128" width="42.5" height="14" />
  <rect class="burst burst-br" x="55" y="128" width="42.5" height="14" />
  <line x1="55" y1="155" x2="225" y2="155" class="time-axis" />
  <text x="140" y="172" text-anchor="middle" class="axis-label">time</text>

  <text x="380" y="18" text-anchor="middle" class="panel-title">Trot</text>
  <text x="285" y="49" text-anchor="end" class="leg-label">FL</text>
  <text x="285" y="79" text-anchor="end" class="leg-label">FR</text>
  <text x="285" y="109" text-anchor="end" class="leg-label">BL</text>
  <text x="285" y="139" text-anchor="end" class="leg-label">BR</text>
  <rect class="burst burst-fl" x="295" y="38" width="85" height="14" />
  <rect class="burst burst-fr" x="380" y="68" width="85" height="14" />
  <rect class="burst burst-bl" x="380" y="98" width="85" height="14" />
  <rect class="burst burst-br" x="295" y="128" width="85" height="14" />
  <line x1="295" y1="155" x2="465" y2="155" class="time-axis" />
  <text x="380" y="172" text-anchor="middle" class="axis-label">time</text>

  <text x="620" y="18" text-anchor="middle" class="panel-title">Bound</text>
  <text x="525" y="49" text-anchor="end" class="leg-label">FL</text>
  <text x="525" y="79" text-anchor="end" class="leg-label">FR</text>
  <text x="525" y="109" text-anchor="end" class="leg-label">BL</text>
  <text x="525" y="139" text-anchor="end" class="leg-label">BR</text>
  <rect class="burst burst-fl" x="535" y="38" width="85" height="14" />
  <rect class="burst burst-fr" x="535" y="68" width="85" height="14" />
  <rect class="burst burst-bl" x="620" y="98" width="85" height="14" />
  <rect class="burst burst-br" x="620" y="128" width="85" height="14" />
  <line x1="535" y1="155" x2="705" y2="155" class="time-axis" />
  <text x="620" y="172" text-anchor="middle" class="axis-label">time</text>
</svg>

Stance/contact windows per leg, time along x. Front-left (FL) and front-right (FR) are top/orange, back-left (BL) and back-right (BR) are bottom/purple-ish. Same four units, different inhibition adjacency. **Walk**: four-beat sequence (one leg at a time). **Trot**: diagonal pairs sync. **Bound**: front pair (FL+FR) synced, then back pair (BL+BR).

The way these gaits form from CPGs has been extensively studied for various quadrupeds in the literature.

> **[CPG Review](https://doi.org/10.1016/j.neunet.2008.03.014)** - *Auke Jan Ijspeert∗†*

>
> A review on CPGs for locomotive control in animals and robots. This covers how gaits arise from these simple circuits.

### Adaptation

When input current $I$ is raised and the firing rate increases, gait frequency climbs with it. Swap the inhibition graph and the gait swaps. A handful of hyperparams/inputs replaces an entire neural network!

This TED talk on a CPG-driven salamander robot shows how robust the idea is. Swimming is typically a difficult control problem, but CPGs handle it naturally.

<figure class="video-embed">
  <div class="video-frame">
    <iframe
      src="https://www.youtube-nocookie.com/embed/K926HAKRFvw"
      title="Auke Ijspeert TED talk on neuromorphic robots"
      loading="lazy"
      referrerpolicy="strict-origin-when-cross-origin"
      allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
      allowfullscreen
    ></iframe>
  </div>
  <figcaption><strong>Amphibious CPGs:</strong> TED talk on CPG-driven salamander robots.</figcaption>
</figure>

---

## The OZAKI¹² Way

Below are the two walking quadrupedal robots, controlled by CPGs and Simulink MQIF spiking neurons.

No neural network.

No MPC solver.

No online optimisation.

> **CPG control in action**
>
> Synapider and NeuroPup walking and a single integrate-and-fire burst trace.
>
> ![Walking robots](../../images/robots.gif)
> ![Spiking LIF neuron](../../images/neuron.gif)

---

In nature, locomotion is ultimately resolved by attractor dynamics.

Once again, periodic *bias*, and 2-4 neurons connected in the simplest (analogous) manner, replaces an entire blind neural network and millions of training examples.

That's the OZAKI¹² way.

> **Rhythm does not need to be learned.**

**It's in our wiring**

**- OZAKI¹²**
