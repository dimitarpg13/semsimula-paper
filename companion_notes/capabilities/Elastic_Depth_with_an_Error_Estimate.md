# Elastic Depth with an Error Estimate

**What this note is.** A proposal: let the user, or the model token by token, choose how many integration steps a forward pass takes, with a known law for what fewer steps cost and a per-token estimate of the error. What it rests on, why the present models cannot do it, how it would be built, and the test that decides it. Status 2026-12-04: proposal, not built; it needs a training run.

## 1. The capability

At inference the depth time $T$ is fixed and the number of steps $N$ is a free choice, below the trained count as well as above it. Quality falls along a known curve as $N$ falls. Each token also reports how far its step lies from the continuous flow, so a decoder can spend more steps where that estimate is large and fewer where it is small. The use is speed: a forward pass costs in proportion to $N$, so a decoder that needs fewer steps on most tokens decodes faster.

A transformer has no counterpart. Its blocks are separate maps with no flow between them (FF14 lies 5.03 nats from the flow its blocks would define), so there is no "layer 3.5" and no error law. Early exit and layer dropping are trained workarounds that skip maps.

## 2. What the present models show

- **Each layer is a sample of a flow.** SR2-NP-L8's per-layer flow converges 0.191 nats from the trained model ([The_Per_Layer_Flow_Test_on_Fresh_Batches.md](../depth_ladder/The_Per_Layer_Flow_Test_on_Fresh_Batches.md), §6).
- **But the trained step is the better model.** Refined inside each layer, the model gets worse by those 0.19 nats; refined as a whole stack it diverges (1.95 nats at four steps per layer). More steps do not help a model trained at one step count.
- **Training at several step counts fixes refinement, not coarsening.** K2-L8-R6-VS-CODE, trained at $N$ drawn from $\lbrace 8, 12, 16 \rbrace$, refines within 0.008 nats at every $N$ from 9 to 16, including counts it never saw, for a cost of 0.020 nats at $N = 8$. Below its trained range it fails: +0.175 nats at $N = 6$ and +2.568 at $N = 4$ ([Code_Depth_Runs.md](../depth_ladder/Code_Depth_Runs.md), §8). With one set of weights per layer, $N \lt L$ cannot be a refinement: some layers' weights must cover more than their trained time.

## 3. How it would be built

**Weights continuous in depth time.** Replace the per-layer parameters $\theta_{\ell}$ by a function $\theta(t)$ of depth time $t \in [0, T]$, for example linear interpolation between $L$ anchor sets, so that any step of any length has weights to use. The step at time $t$ with step size $\tau$ uses $\theta$ at the step's midpoint.

**Training at random step counts, coarse ones included.** Each optimizer step draws $N$ from a range that reaches below the anchor count, for example $\lbrace 4, \ldots, 16 \rbrace$ at $L = 8$, so that coarse steps are trained to approximate the same function as fine ones. The objective can add half of the penalty at the coarsest count, as proposed in [Near_Flow_Criteria.md](../depth_ladder/Near_Flow_Criteria.md), §4.6, so that the stack's departure from its flow is penalised directly.

**The error law.** For the second-order splitting the departure of a step of length $\tau$ from the flow scales as $\tau^{3}$ per step, so the stack's penalty at $N$ steps scales as $(T / N)^{2}$ once the steps are small ([Near_Flow_Criteria.md](../depth_ladder/Near_Flow_Criteria.md), §4.1).

**The per-token error estimate.** The same section gives the step's departure from its flow at leading order, relative to the [kick share](../depth_ladder/The_Per_Layer_Flow_Test.md#n-kick-share) $\kappa$:

$$\frac{g}{\kappa} \approx \frac{\Omega_{r} \tau}{6}, \qquad \Omega_{r} = \frac{\lVert \dot{r} \rVert}{\lVert r \rVert},$$

with $r$ the remainder force the explicit kick applies and $\Omega_{r}$ its relative rate of change along the trajectory. Both are available inside the step: $\kappa$ from the kick's displacement against the step's, $\Omega_{r}$ from the remainder at two points of the step. A decoder can halve the step for the tokens whose estimate exceeds a tolerance.

## 4. The test that decides it

1. **CPU, on the existing variable-step model.** Does the per-token estimate predict which tokens change most when the step is refined? Read the estimate at the trained $N$ and the per-token change of the loss between $N = 8$ and $N = 16$, and report their rank correlation. No training needed.
2. **GPU arm.** SR2-NP-L8 with depth-continuous weights, trained at $N$ drawn from 4 to 16. Calls to set before it runs: its perplexity at $N = 8$ against SR2-NP-L8's; the penalty at $N = 4$ and $N = 6$; whether the penalty follows $(T/N)^{2}$; the speed-up at a fixed loss when the per-token estimate chooses the steps.

## 5. Risks

- Weights continuous in depth may cost perplexity at the anchor count, as variable-step training costs 0.020 nats.
- The trained step may again settle where coarse steps are cheap only because the model has learned to rely on them, as the fixed-step models did; the coarsest trained count bounds what can be saved.
- The leading-order estimate assumes the step is near the asymptotic range; SR2-NP-L8's top layers sit just outside it.
