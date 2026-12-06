# Invention disclosure: a causal batch-whitening normalization layer for autoregressive models, with the whitening computation off the critical path

**Inventors:** Amir Rosen (arosen@nvidia.com), Guy Koren (gkoren@nvidia.com), Hadar Sivan (hsivan@nvidia.com)  
**Date:** November 18, 2026  
**Disclosure status:** not publicly disclosed. Shared internally only.

---

## 1. Field

Training deep neural networks that use normalization layers: transformers and other sequence models, including large language models (LLMs), and convolutional vision models (e.g. ResNet, EfficientNet). Specifically, normalization layers that *whiten* (decorrelate) activations using batch statistics, and their efficient execution on GPUs.

## 2. Terms used

| Term | Meaning |
|---|---|
| Channel | One coordinate of a layer's input vector (e.g. one of the 384 features of a token) |
| Batch | The training examples processed in one step: $B$ sequences of $T$ tokens, each token a vector of $C$ channels ($B \times T \times C$; in our tests $64 \times 256 \times 384$). For the statistics the layer treats them as $N = B \cdot T$ token vectors, the rows of $X \in \mathbb{R}^{N \times C}$ |
| Notation | Lowercase $x, y, z$: one token vector ($C$ channels). Uppercase $X$: the whole batch, one token per row. Per-token formulas such as $y = W(x - \mu)$ are applied to every row of $X$, with the same $W$ and $\mu$ |
| Batch statistics | The mean $\mu_B$ ($C$ values) and covariance $\Sigma_B$ ($C \times C$) of the channels, computed over all $N$ tokens of the current batch |
| Running statistics | Exponential moving averages of the batch statistics over previous steps, $\mu_R$ and $\Sigma_R$, kept in buffers. Each step: $\mu_R \leftarrow (1-m)\,\mu_R + m\,\mu_B$, and likewise for $\Sigma_R$. The momentum $0 < m \le 1$ is the weight of the newest batch (0.7 in our tests) |
| Whitening | Two steps. (1) From the whole batch, compute the mean $\mu$ and covariance $\Sigma$ of the channels, and a matrix $W$ with $W \Sigma W^T = I$. (2) Apply the same map to every token: $y = W(x - \mu)$; for the whole batch, $Y = (X - \mathbf{1}\mu^T)\,W^T$. The covariance of the outputs over the batch, $\frac{1}{N}\sum_i y_i y_i^T$, is then $W \Sigma W^T = I$: unit variances on the diagonal, no correlations between channels. The batch enters each token's output through $\mu$ and $W$ |
| Cholesky / symmetric (ZCA) whitening | Two choices of $W$: $L^{-1}$ with $\Sigma = L L^T$ (triangular), or $\Sigma^{-1/2}$ (symmetric) |
| Forward / backward pass | Computing the network's output, then computing the gradients used to update the weights |
| Autoregressive, causal | A model that predicts each token from earlier tokens only. Causal: the output at position $t$ depends only on positions $\le t$ |
| Step time | The wall-clock time of one training step: forward pass, backward pass and weight update |
| Critical path | The longest chain of operations that each depend on the previous one; its length sets the minimum step time. Work off the critical path runs concurrently with it and adds no time if it finishes before its result is needed, although it shares the GPU's resources |
| GPU stream | A queue of GPU operations. Two streams run concurrently; events order work between them |

## 3. Background: normalization in LLMs

Normalization layers standardize activations so that deep networks train faster and more stably.

- **BatchNorm** standardizes each channel using statistics over the batch (one mean and variance per channel). In training it uses the current batch's statistics and keeps running averages of them, which are used at inference. It is standard in vision models.
- **LayerNorm** standardizes each token using statistics over its own channels (one mean and variance per token). It keeps no running statistics: the same computation runs in training and at inference. It is standard in LLMs: it uses only the token itself, so it does not depend on the batch or on other positions.
- **Batch whitening (BW)** extends BatchNorm: it uses the batch's full channel covariance instead of only the variances, so it also removes the correlations between channels (Figure 1). Whitening a layer's input improves the conditioning of the optimization (Decorrelated Batch Normalization, Section 7).

Like BatchNorm, standard BW computes its statistics over the whole batch, which breaks causality in an LLM (Problem 1). The invention makes BW causal: in training, its output uses only running statistics of previous batches, while its gradient still uses the current batch. Its layer combines the whitening with a per-token normalization, as in LayerNorm (Section 6.4). In our nanoGPT tests this layer reaches LayerNorm's final training loss in 11–16% fewer steps (Section 8).

![Figure 1](disclosure_figs/fig1_whitening.png)

<span style="color:#8a8a8a; font-style:italic">**Figure 1.** Whitening of two correlated channels. (a) The input points. (b) The same points after Cholesky whitening, $W = L^{-1}$. (c) The same points after symmetric (ZCA) whitening, $W = \Sigma^{-1/2}$. In (b) and (c) the channels are uncorrelated with unit variance (the circle). The two results differ only by a rotation $Q$, as the two marked points show: $\Sigma^{-1/2} = Q\,L^{-1}$. This rotation is what lets the invention pair any forward whitening matrix with the Cholesky gradient (Section 6.2).</span>

## 4. Problems

**Problem 1: batch whitening is not causal.** In an autoregressive model the output at position $t$ may depend only on positions $\le t$. Batch statistics include every position of every sequence in the batch, so the output at $t$ depends on later tokens (Figure 2a). During training the model partly sees the answer; at inference, with stored statistics, it computes a different function. This leakage is one reason LLMs use LayerNorm rather than BatchNorm. The literature gives others: fluctuating batch statistics in language data, variable sequence lengths, and dependence on batch size. BatchNorm variants with running statistics exist (Section 7), but we found no causal *whitening* layer that still learns from the current batch's covariance.

![Figure 2](disclosure_figs/fig2_causality.png)

<span style="color:#8a8a8a; font-style:italic">**Figure 2.** (a) Standard batch whitening: future tokens (red) affect the output at position $t$ through the batch statistics. (b) This invention: the forward pass uses only statistics of previous batches.</span>

**Problem 2: batch whitening is too slow to win in wall-clock time.**

- **The whitening math sits on the critical path.** Statistics, factorization or iteration, and the gradient through them are a chain of small GPU operations in series with the main computation, in every layer (Figure 4a).
- **The choice of whitening matrix is tied to its cost.** Cholesky whitening is cheap and has a closed-form gradient. Symmetric (ZCA) whitening needs an eigendecomposition or Newton–Schulz iterations, and backpropagating through them is expensive. In our tests the symmetric forward trained better (Section 8), but the best choice can differ between models, so cost should not dictate it.

In our measurements, an unoptimized BW layer took about 2× LayerNorm's step time (27.7 against 13.94 ms), and Newton–Schulz ZCA with the gradient through its iterations 1.55×. The per-step advantage was lost in wall-clock time.

## 5. The invention in brief

A whitening layer that uses **only the past in its output and the present in its gradient.**

1. **Causal forward, current-batch gradient.** The output whitens the input with a mean and whitening matrix from previous batches only, $y = W_R(x - \mu_R)$ for each token $x$. A second term, equal in value but computed from the current batch's statistics, is added and subtracted ($+z - \mathrm{sg}(z)$, with $\mathrm{sg}$ = stop-gradient). It changes nothing in the forward pass but carries the gradient through the current batch's mean and covariance. The layer is causal by construction, for any number of stacked layers, and still learns from the current batch.
2. **Any forward whitening matrix, Cholesky gradient.** The forward may use a Cholesky, symmetric (ZCA) or other whitening matrix. The backward always uses the cheap closed-form Cholesky gradient. It is exact for a Cholesky forward; for any other forward matrix, its only approximation is treating the rotation between that matrix and the Cholesky one as constant.
3. **Whitening work off the critical path.** Because the forward needs only last step's matrix, this step's statistics, factorization and the next step's matrix are computed on a side GPU stream, concurrently with the forward and backward passes. For a symmetric forward, the Newton–Schulz iterations run during the backward pass.
4. **Fused per-token normalization.** The per-token normalization that whitening needs after it (LayerNorm without gain or bias) is computed inside the same layer, forward and backward.

The elements depend on each other: (1) is what makes (3) possible, since the forward never waits for this step's matrix. (1) also makes (2) consistent: the gradient path's value equals the forward output whatever the forward matrix is. (2) removes the cost that made a symmetric forward impractical.

## 6. Detailed description

### 6.1 One training step

Figure 3 shows one layer in training step $t$. The gain $\gamma$ and bias $\beta$, applied after the whitening, are omitted.

![Figure 3](disclosure_figs/fig3_training_step.png)

<span style="color:#8a8a8a; font-style:italic">**Figure 3.** One training step of the layer. Blue: the forward value, computed only from the history buffers. Red: the gradient path through the current batch's statistics. Green: the update of the history buffers for the next step. $\mathrm{sg}$ = stop-gradient; $c = W_R(\mu_B - \mu_R)$ is held constant.</span>

1. **Forward value (causal).** $y_R = W_R(x - \mu_R)$ for each token $x$, with $\mu_R$ and $W_R$ from the history buffers. This is one matrix product with a folded bias.
2. **Gradient path.** From the current batch, compute $\mu_B$, $\Sigma_B$, the mixed and shrunk covariance $A_B = \mathrm{shrink}\big((1-m)\Sigma_R + m\Sigma_B\big)$, its Cholesky factor $L_B$, and $R = W_R L_B$, held constant. Then $z = R\,L_B^{-1}(x - \mu_B) + c$ equals $y_R$ in value but is a function of $\mu_B$ and $\Sigma_B$.
3. **Output.** $y = y_R + z - \mathrm{sg}(z)$: the value is $y_R$, and the gradient flows through $z$. In the implementation this is a custom backward that computes the same gradient directly.
4. **Backward.** The gradient reaches the input through the whitening and through $\mu_B$ and $\Sigma_B$, via the closed-form Cholesky gradient. On the activations this costs three large matrix products ($g^T X$ and two for the input gradient); the rest is $C \times C$ work.
5. **Update for step $t+1$.** $\mu_R \leftarrow (1-m)\mu_R + m\mu_B$, $\Sigma_R \leftarrow (1-m)\Sigma_R + m\Sigma_B$. The next $W_R$ is the whitening matrix of $A_B$: $L_B^{-1}$ for a Cholesky forward, or $A_B^{-1/2}$ by Newton–Schulz iterations for a symmetric forward.

Here $m$ is the momentum, and shrinkage keeps the diagonal and scales the off-diagonal terms by a factor $f < 1$: $\mathrm{shrink}(\Sigma) = f\,\Sigma + (1-f)\,\mathrm{diag}(\Sigma)$.

### 6.2 Why the Cholesky gradient is right for any forward whitening matrix

Any whitening matrix of $A$ is a rotation of the Cholesky one: $W = Q\,L^{-1}$, with $Q = W L$ orthogonal (Figure 1). For a Cholesky forward $Q = I$; for a symmetric forward $Q = A^{-1/2} L$.

The gradient is taken through $R\,L_B^{-1}$ with $R = W_R L_B$ held constant, whose value is exactly $W_R$. For a Cholesky forward this is the exact gradient. For any other forward matrix, the only approximation is that the rotation $Q$ is treated as constant. So any forward whitening matrix gets a closed-form, iteration-free backward.

**Verified numerically:** with the same $W_R$, the outputs and all gradients are bit-identical to the Cholesky layer. The cached next matrix satisfies $W A_B W = I$ to $4 \times 10^{-15}$ in float64 and $9 \times 10^{-6}$ in float32. The optimized implementation matches the unoptimized reference to $5 \times 10^{-7}$ over 20 training steps.

### 6.3 Scheduling off the critical path

![Figure 4](disclosure_figs/fig4_streams.png)

<span style="color:#8a8a8a; font-style:italic">**Figure 4.** GPU schedule of one step (schematic). (a) Conventional batch whitening runs the whitening chain in series. (b) In this invention the main stream does only the whitening product in the forward pass and two matrix products in the backward pass. The rest runs on a side stream, ordered by events E1 and E2.</span>

- **During the forward pass (side stream):** batch statistics (from $X^T X$ and the column sums), the running-statistics update, the Cholesky factor $L_B$ and $R$. Event E1 marks them ready; they are first needed in the backward pass.
- **During the backward pass (side stream):** for a symmetric forward, the Newton–Schulz iterations for the next step's $W_R$ (10 coupled iterations, matrix products only). Event E2 orders their use in the next step. For a Cholesky forward the next $W_R$ is $L_B^{-1}$, already computed.
- **Main stream:** forward, one matrix product and the fused per-token normalization. Backward, $g^T X$, then two matrix products for the input gradient after waiting on E1.
- **Details:** a high-priority side stream keeps the small $C \times C$ kernels from queuing behind large ones. If no backward pass runs (e.g. evaluation), the next forward computes $W_R$ itself.

### 6.4 Placement and fused per-token normalization

![Figure 5](disclosure_figs/fig5_placement_inference.png)

<span style="color:#8a8a8a; font-style:italic">**Figure 5.** (a) The layer replaces the LayerNorm before each MLP of a transformer block; its per-token normalization is fused into it. (b) At inference the whitening is a fixed linear map that can be merged into the following linear layer.</span>

After whitening, the norm of individual tokens still varies. A per-token normalization (LayerNorm without gain or bias) after the whitening fixes this and is needed for the gain over LayerNorm. It is computed inside the layer, forward and backward, instead of as a separate module.

### 6.5 Inference

At inference the layer uses its stored statistics. It is then a fixed affine map, $x \mapsto (\gamma \odot W_R)(x - \mu_R) + \beta$, causal for any batch, including a single sequence (Figure 5b).

- **Per-token normalization before the whitening, or none:** the map is merged into the next linear layer, $W' = W_{\text{lin}}(\gamma \odot W_R)$, with the bias folded in. The whitening adds no inference cost.
- **Per-token normalization after the whitening (as tested here):** the whitening and the linear layer run as one matrix product with stacked weights, $[W_{\text{lin}} P (\gamma \odot W_R);\ P(\gamma \odot W_R)]$, with $P$ the centering projection. The second block gives each token's norm, applied as a scale at the end of the product.

### 6.6 Variants

- **Forward matrix:** Cholesky, symmetric, or any $Q L^{-1}$ (e.g. partway between the two), computed by Newton–Schulz, polar iterations on $L$, eigendecomposition, or other matrix-function iterations, with any number of iterations.
- **Where the deferred work runs:** a side stream, a stream shared across layers, another device or process, or recomputed every $k$ steps.
- **Statistics:** grouped (block-diagonal) whitening, other momentum or shrinkage rules.
- **Normalization:** other per-token normalizations (e.g. RMSNorm), before or after the whitening, or none.
- **Architectures:** any network with normalization layers: transformers (before MLP or attention sublayers) and convolutional vision models, where the statistics are over images and spatial positions and the layer replaces BatchNorm.

## 7. Prior art and differences

| Prior art | What it does | What it lacks compared with this invention |
|---|---|---|
| Decorrelated Batch Normalization (Huang et al., CVPR 2018) | ZCA batch whitening by eigendecomposition, gradient through it | Not causal; slow on GPUs; on the critical path |
| IterNorm: "Iterative Normalization: Beyond Standardization Towards Efficient Whitening" (Huang et al., CVPR 2019) | ZCA whitening by Newton–Schulz, gradient through the iterations | Not causal; expensive backward through the iterations; on the critical path |
| Cholesky whitening: "Whitening and Coloring Batch Transform for GANs" (Siarohin et al., ICLR 2019); gradient from "Differentiation of the Cholesky decomposition" (Murray, 2016) | Cholesky whitening with a closed-form gradient | Not causal; on the critical path; the gradient is used only with a triangular forward matrix |
| Batch Renormalization (Ioffe, NeurIPS 2017) | Per-channel standardization using running statistics in the value, gradient through the batch statistics | Per-channel only: no whitening matrix or covariance gradient; not a causality fix |
| Online Normalization (Chiley et al., NeurIPS 2019) | Per-channel normalization with running statistics in the forward pass and a corrected backward pass | Per-channel only; not a causality fix |
| Moving Average Batch Normalization: "Towards Stabilizing Batch Statistics in Backward Propagation of Batch Normalization" (Yan et al., ICLR 2020) | Per-channel BatchNorm with moving-average statistics in the forward and backward passes | Per-channel only; not a causality fix |
| PowerNorm (Shen et al., ICML 2020) | Transformer normalization with a running quadratic mean in the forward pass, approximate backward | Per-channel only, no covariance gradient; causal forward, but causality is not its goal |
| Running-covariance whitening layers (e.g. "blocked-decorr" by cloneofsimo, open source on GitHub) | Forward whitening with a running block-wise covariance, by eigendecomposition | No gradient through the current batch's covariance; on the critical path |
| Stochastic Whitening Batch Normalization (Zhang et al., CVPR 2021; US Patent 12,182,685) | Learns the whitening matrix online with a separate whitening loss | No gradient through the covariance; no pairing of a forward matrix with the Cholesky gradient |
| Second-order optimizers: Shampoo (Gupta et al., ICML 2018), K-FAC (Martens and Grosse, ICML 2015), FOSI (Sivan et al., ICLR 2024) | Precondition the weight update with curvature; Shampoo and K-FAC compute inverse matrix roots off the critical path and use them stale | Optimizers: they change the weight update, not the model; no normalization layer, no causality |

**What is new**, to our knowledge:

- **Causal batch whitening:** a whitening matrix from previous batches in the forward pass, with the gradient through the current batch's covariance, causal for any stack of layers. The closest prior art is per-channel (Batch Renormalization, Online Normalization, Moving Average BatchNorm, PowerNorm); the novelty is the whitening matrix and its covariance gradient.
- **Any forward whitening matrix with the Cholesky gradient,** the rotation between them held constant, made consistent by the causal construction.
- **The next step's whitening matrix computed off the critical path,** in particular the symmetric matrix's iterations deferred into the backward pass.
- **The per-token normalization fused into the whitening layer.**

## 8. Results (nanoGPT, character-level Shakespeare)

**Setting:** 6 layers, width 384, context 256, batch 64, no dropout. Learning rate 1.5e-3, 5000 steps, one NVIDIA H100. BW on every MLP input, momentum 0.7, shrinkage 0.8. All hyperparameters are identical between methods; only the normalization changes.

**Causality is checked, not assumed:** a startup check measures, on the real model, whether changing later tokens changes earlier outputs, and refuses to train if it does. Unit tests confirm the same for stacks of 1–3 layers.

![Figure 6](disclosure_figs/fig6_results.png)

<span style="color:#8a8a8a; font-style:italic">**Figure 6.** Step time, steps and wall time to reach LayerNorm's final training loss.</span>

| Normalization | ms / step | Mean train loss vs LayerNorm | Steps to LayerNorm's final loss | Wall time to that loss |
|---|---|---|---|---|
| LayerNorm | 13.94 | 0% | 5000 | 69.7 s |
| BW, Newton–Schulz ZCA, gradient through the iterations (prior approach) | 21.55 | −17.1% | 4232 | 91.2 s (+30.9%) |
| BW, this invention, Cholesky forward | 15.72 | −14.6% | 4438 | 69.8 s (+0.1%) |
| **BW, this invention, symmetric forward** | **15.77** | **−17.2%** | **4214** | **66.5 s (−4.7%)** |

BW rows are means of 3 seeds (symmetric forward: 4200, 4250 and 4193 steps); LayerNorm is one seed. Step times are synchronized 100-step blocks.

- **Either forward matrix at the same cost:** 15.72 and 15.77 ms per step, against 21.55 ms for backpropagating through the Newton–Schulz iterations.
- **The symmetric forward trains best in this setting:** it matches Newton–Schulz ZCA in steps, at the Cholesky layer's cost, and is the only BW variant here that beats LayerNorm in wall-clock time.
- **Step time of the layer, by implementation stage:** original 27.7 ms; fused passes and closed-form backward 16.8; fused normalization and faster layouts 16.1; statistics on the side stream 15.7 (Cholesky forward); symmetric forward 15.77.

**Scope of the speed results.** The wall-clock gain is small (−4.7%) and was measured on one model. The layer still costs more per step than LayerNorm (15.77 against 13.94 ms), and its matrix work grows as $O(C^3)$ with the width $C$, so at other sizes the per-step gain may or may not outweigh it. The speed contribution of the invention is that the whitening work is off the critical path and that the forward matrix's cost no longer depends on its type; it is not a guaranteed wall-clock win over LayerNorm.

---

Implementation: `nlp/nano_gpt/model.py` (`renorm_fast_whiten`, `bw_whiten="ns_chol"`); checks in `nlp/nano_gpt/check_ns_chol.py`; figures from `nlp/docs/make_disclosure_figs.py`; technical summary in `nlp/docs/bw_ns_chol.html`.
