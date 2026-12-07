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

Like BatchNorm, standard BW computes its statistics over the whole batch, which breaks causality in an LLM (Problem 1). The invention makes BW causal: in training, its output uses only running statistics of previous batches, while its gradient still uses the current batch. Its layer combines the whitening with a per-token normalization, as in LayerNorm (Section 6.4). In our nanoGPT tests this layer reaches LayerNorm's final training loss in 11–16% fewer steps, and on OpenWebText it also ends with lower validation loss, in 7% less training time (Section 8).

![Figure 1](disclosure_figs/fig1_whitening.png)

<span style="color:#8a8a8a; font-style:italic">**Figure 1.** Whitening of two correlated channels. (a) The input points. (b) The same points after Cholesky whitening, $W = L^{-1}$. (c) The same points after symmetric (ZCA) whitening, $W = \Sigma^{-1/2}$. In (b) and (c) the channels are uncorrelated with unit variance (the circle). The two results differ only by a rotation $Q$, as the two marked points show: $\Sigma^{-1/2} = Q\,L^{-1}$. This rotation is what lets the invention pair any forward whitening matrix with the Cholesky gradient (Section 6.2).</span>

## 4. Problems

**Problem 1: batch whitening is not causal.** In an autoregressive model the output at position $t$ may depend only on positions $\le t$. Batch statistics include every position of every sequence in the batch, so the output at $t$ depends on later tokens (Figure 2a). During training the model can read part of the answer through the statistics, and it learns to: the training loss drops far below what the model can achieve on its own. At inference, the statistics are stored ones, the leaked information is gone, and the model fails. In our GPT-2 experiments, even a variant designed to limit the leak (per-sequence leave-one-out statistics, which leak once two layers are stacked) was exploited within 2,000 steps: training loss 1.60, but 9.0 when the same model was run with stored statistics, close to an untrained model's 10.8. This leakage is one reason LLMs use LayerNorm rather than BatchNorm. The literature gives others: fluctuating batch statistics in language data, variable sequence lengths, and dependence on batch size. Per-channel normalizations that use running statistics in the forward pass exist (Section 7): mostly for vision, but also for recurrent language models (Online Normalization) and transformer language models (PowerNorm). We found no causal *whitening* layer that still learns from the current batch's covariance.

![Figure 2](disclosure_figs/fig2_causality.png)

<span style="color:#8a8a8a; font-style:italic">**Figure 2.** (a) Standard batch whitening: future tokens (red) affect the output at position $t$ through the batch statistics. (b) This invention: the forward pass uses only statistics of previous batches.</span>

**Problem 2: batch whitening is too slow to win in wall-clock time.**

- **The whitening math sits on the critical path.** Statistics, factorization or iteration, and the gradient through them are a chain of small GPU operations in series with the main computation, in every layer (Figure 4a).
- **The choice of whitening matrix is tied to its cost.** Cholesky whitening is cheap and has a closed-form gradient. Symmetric (ZCA) whitening needs an eigendecomposition or Newton–Schulz iterations, and backpropagating through them is expensive. Which forward matrix trains better can depend on the model and data, so the choice should be free of cost considerations.

In our measurements, an unoptimized BW layer took about 2× LayerNorm's step time (27.7 against 13.94 ms), and Newton–Schulz ZCA with the gradient through its iterations 1.55×. The per-step advantage was lost in wall-clock time.

## 5. The invention in brief

A whitening layer that uses **only the past in its output and the present in its gradient.**

1. **Causal forward, current-batch gradient.** The output whitens the input with a mean and whitening matrix from previous batches only, $y = W_R(x - \mu_R)$ for each token $x$. A second term, equal in value but computed from the current batch's statistics, is added and subtracted ($+z - \mathrm{sg}(z)$, with $\mathrm{sg}$ = stop-gradient). It changes nothing in the forward pass but carries the gradient through the current batch's mean and covariance. The layer is causal by construction, for any number of stacked layers, and still learns from the current batch.
2. **Any forward whitening matrix, Cholesky gradient.** The forward may use a Cholesky, symmetric (ZCA) or other whitening matrix. The backward always uses the cheap closed-form Cholesky gradient. It is exact for a Cholesky forward; for any other forward matrix, its only approximation is treating the rotation between that matrix and the Cholesky one as constant.
3. **Whitening work off the critical path.** The forward output needs only last step's matrix, so this step's statistics and factorization, needed only in the backward pass, and the next step's matrix are computed on a side GPU stream, concurrently with the forward and backward passes. What stays on the critical path is one matrix product per layer in the forward pass and, in the backward pass, the layer's gradient: three large matrix products and a small closed-form Cholesky step.
4. **Fused per-token normalization.** The per-token normalization that whitening needs after it (LayerNorm without gain or bias) is computed inside the same layer, forward and backward.

The elements depend on each other: (1) is what makes (3) possible, since the forward needs neither this step's statistics nor its matrix. (1) also makes (2) possible: since the forward value comes from the history, the gradient path only has to equal it in value, and with the constant $R = W_R L_B$ a path built from the Cholesky factor, $R\,L_B^{-1} = W_R$, does so for any forward matrix $W_R$. Without (1), a symmetric forward computed from the current batch would be paired with the gradient of a different function. (2) removes the cost that made a symmetric forward impractical.

## 6. Detailed description

### 6.1 One training step

Figure 3 shows one layer in training step $t$. The gain $\gamma$ and bias $\beta$, applied after the whitening, are omitted.

![Figure 3](disclosure_figs/fig3_training_step.png)

<span style="color:#8a8a8a; font-style:italic">**Figure 3.** One training step of the layer. Blue: the forward value, computed only from the history buffers. Red: the gradient path through the current batch's statistics. Green: the update of the history buffers for the next step. $\mathrm{sg}$ = stop-gradient; $c = W_R(\mu_B - \mu_R)$ is held constant. The figure shows data flow, not timing (see Figure 4). $z$ is never computed as a tensor: its value is $y_R$, and only its gradient is computed, in the backward pass.</span>

1. **Forward value (causal).** $y_R = W_R(x - \mu_R)$ for each token $x$, with $\mu_R$ and $W_R$ from the history buffers. This is one matrix product with a folded bias.
2. **Gradient path.** From the current batch, compute $\mu_B$, $\Sigma_B$, the mixed and shrunk covariance $A_B = \mathrm{shrink}\big((1-m)\Sigma_R + m\Sigma_B\big)$, its Cholesky factor $L_B$, and $R = W_R L_B$, held constant. Then $z = R\,L_B^{-1}(x - \mu_B) + c$ equals $y_R$ in value but is a function of $\mu_B$ and $\Sigma_B$. It must equal $y_R$ so that its gradient is that of the layer's actual output: its derivative with respect to $x$ is $R\,L_B^{-1} = W_R$, the matrix the forward applies, plus the terms through $\mu_B$ and $\Sigma_B$.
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

<span style="color:#8a8a8a; font-style:italic">**Figure 4.** GPU schedule of one step (schematic). (a) Conventional batch whitening runs the whitening chain in series. (b) In this invention the main stream does the whitening product in the forward pass and, in the backward pass, the layer's gradient with only a small closed-form Cholesky step. Each layer's statistics run on a side stream from when that layer's input exists until that layer's backward needs them (event E1); the last layer has the shortest window. The next step's whitening matrices (W) also run on the side stream, here during the backward pass. Time runs left to right; the bar marks the length of one step.</span>

- **Per layer, during the forward pass (side stream):** as soon as the main stream has produced a layer's input $X$, the side stream computes that layer's statistics ($X^T X$, which is a large product, and the column sums), the running-statistics update, the Cholesky factor $L_B$ and $R$, while the main stream goes on to the next layers. Event E1 marks them ready.
- **When they are needed:** only in that layer's backward, for the gradient through $\mu_B$ and $\Sigma_B$. Their window is the rest of the forward pass plus the backward of the later layers; it is longest for the first layer and shortest for the last. If they are not ready in time, the main stream waits on E1.
- **Main stream:** forward, one matrix product and the fused per-token normalization. Backward, the layer's gradient, including the gradient through the current batch's statistics; it needs the incoming gradient, so it is computed in series like any other gradient: $g^T X$, the small $C \times C$ closed-form Cholesky gradient (after E1), and two matrix products for the input gradient.
- **The next step's matrix (side stream):** for a Cholesky forward it is $L_B^{-1}$, already computed. For a symmetric forward, 10 coupled Newton–Schulz iterations (matrix products only), which can run at any time before the next step's forward pass; event E2 orders their use there. We run them during the backward pass, which measured 6% faster per step than running them in the forward pass (15.77 against 16.82 ms, 6-layer model).
- **The side stream shares the GPU** with the main stream, so its work is hidden only as far as the GPU has spare capacity.
- **Details:** a high-priority side stream keeps the small $C \times C$ kernels from queuing behind large ones. If no backward pass runs (e.g. evaluation), the next forward computes $W_R$ itself.

### 6.4 Placement and fused per-token normalization

![Figure 5](disclosure_figs/fig5_placement_inference.png)

<span style="color:#8a8a8a; font-style:italic">**Figure 5.** (a) The layer replaces the LayerNorm before the MLP of a transformer block (in every block, or in the first blocks only); its per-token normalization is fused into it. (b) At inference the whitening is a fixed affine map. It merges exactly into the following linear layer if no per-token normalization follows it; with one after it (as tested here), the whitening and the linear layer run as one matrix product with stacked weights, then a per-token scale.</span>

After whitening, the norm of individual tokens still varies. A per-token normalization (LayerNorm without gain or bias) after the whitening fixes this and is needed for the gain over LayerNorm. It is computed inside the layer, forward and backward, instead of as a separate module.

### 6.5 Inference

At inference the layer uses its stored statistics. The whitening is then a fixed affine map, $x \mapsto (\gamma \odot W_R)(x - \mu_R) + \beta$, causal for any batch, including a single sequence (Figure 5b).

- **Per-token normalization before the whitening, or none:** the map is merged into the next linear layer, $W' = W_{\text{lin}}(\gamma \odot W_R)$, with the bias folded in. The whitening adds no inference cost.
- **Per-token normalization after the whitening (as tested here):** the whitening and the linear layer run as one matrix product with stacked weights, $[W_{\text{lin}} P (\gamma \odot W_R);\ P(\gamma \odot W_R)]$, with $P$ the centering projection. The second block gives each token's norm, applied as a scale at the end of the product.

### 6.6 Variants

- **Forward matrix:** Cholesky, symmetric, or any $Q L^{-1}$ (e.g. partway between the two), computed by Newton–Schulz, polar iterations on $L$, eigendecomposition, or other matrix-function iterations, with any number of iterations.
- **Where the work off the critical path runs** (the batch statistics, $L_B$, $R$, $c$, the history update and the next step's $W_R$): a side stream, a stream shared across layers, another device or process, or recomputed every $k$ steps.
- **Statistics:** grouped (block-diagonal) whitening, other momentum or shrinkage rules.
- **Normalization:** other per-token normalizations (e.g. RMSNorm), before or after the whitening, or none.
- **Architectures:** any network with normalization layers: transformers (before MLP or attention sublayers) and convolutional vision models, where the statistics are over images and spatial positions and the layer replaces BatchNorm.

## 7. Prior art and differences

| Prior art | What it does | What it lacks compared with this invention |
|---|---|---|
| Decorrelated Batch Normalization (Huang et al., CVPR 2018) | ZCA batch whitening by eigendecomposition, gradient through it | Not causal; slow on GPUs; on the critical path |
| IterNorm: "Iterative Normalization: Beyond Standardization Towards Efficient Whitening" (Huang et al., CVPR 2019) | ZCA whitening by Newton–Schulz, gradient through the iterations | Not causal; expensive backward through the iterations; on the critical path |
| Cholesky whitening: "Whitening and Coloring Batch Transform for GANs" (Siarohin et al., ICLR 2019); gradient from "Differentiation of the Cholesky decomposition" (Murray, 2016) | Cholesky whitening with a closed-form gradient | Not causal; on the critical path; the gradient is used only with a triangular forward matrix |
| Batch Renormalization (Ioffe, NeurIPS 2017) | Per-channel standardization using running statistics in the value, gradient through the batch statistics. Evaluated on image classification | Per-channel only: no whitening matrix or covariance gradient; not a causality fix |
| Online Normalization (Chiley et al., NeurIPS 2019) | Per-channel normalization with running statistics in the forward pass and a corrected backward pass. Evaluated on images and on recurrent (RNN, LSTM) language models | Per-channel only; not a causality fix |
| Moving Average Batch Normalization: "Towards Stabilizing Batch Statistics in Backward Propagation of Batch Normalization" (Yan et al., ICLR 2020) | Per-channel BatchNorm with moving-average statistics in the forward and backward passes. Evaluated on image classification and detection | Per-channel only; not a causality fix |
| PowerNorm (Shen et al., ICML 2020) | Transformer normalization with a running quadratic mean in the forward pass, approximate backward. Evaluated on translation and on transformer language modeling (PTB, WikiText-103) | Per-channel only, no covariance gradient; causal forward, but causality is not its goal |
| Running-covariance whitening layers (e.g. "blocked-decorr" by cloneofsimo, open source on GitHub) | Forward whitening with a running block-wise covariance, by eigendecomposition | No gradient through the current batch's covariance; on the critical path |
| Stochastic Whitening Batch Normalization (Zhang et al., CVPR 2021; US Patent 12,182,685) | Learns the whitening matrix online with a separate whitening loss | No gradient through the covariance; no pairing of a forward matrix with the Cholesky gradient |
| Second-order optimizers: Shampoo (Gupta et al., ICML 2018), K-FAC (Martens and Grosse, ICML 2015), FOSI (Sivan et al., ICLR 2024) | Precondition the weight update with curvature; Shampoo and K-FAC compute inverse matrix roots off the critical path and use them stale | Optimizers: they change the weight update, not the model; no normalization layer, no causality |

**What is new**, to our knowledge:

- **Causal batch whitening:** a whitening matrix from previous batches in the forward pass, with the gradient through the current batch's covariance, causal for any stack of layers. The closest prior art is per-channel (Batch Renormalization, Online Normalization, Moving Average BatchNorm, PowerNorm); the novelty is the whitening matrix and its covariance gradient.
- **Any forward whitening matrix with the Cholesky gradient,** the rotation between them held constant, made consistent by the causal construction.
- **The next step's whitening matrix computed off the critical path.**
- **The per-token normalization fused into the whitening layer.**

## 8. Results (nanoGPT)

All runs: one NVIDIA H100, 5000 steps of 64 sequences of 256 tokens, no dropout. Hyperparameters are identical between methods; only the normalization changes. The BW runs use the layer of Sections 5 and 6 with the symmetric forward matrix unless stated otherwise.

**Causality is checked, not assumed:** a startup check measures, on the real model, whether changing later tokens changes earlier outputs, and refuses to train if it does. It passed in every run below, and unit tests confirm the same for stacks of 1–3 layers.

### 8.1 OpenWebText, 12 layers, width 768 (the size of GPT-2 small)

**Setting:** learning rate 6e-4, warmup 100 steps, cosine decay to step 5000. 6e-4 is LayerNorm's best rate among 3e-4 to 3e-3. The run sees 82M tokens, less than one pass over OpenWebText, so training and validation loss agree (no overfitting). BW on the MLP input of the first 6 of the 12 blocks, momentum 0.3, shrinkage 0.95.

![Figure 6](disclosure_figs/fig6_owt.png)

<span style="color:#8a8a8a; font-style:italic">**Figure 6.** (a) Loss of the invention's layer minus LayerNorm's during training, both at learning rate 6e-4 (mean of 3 seeds each). The layer is ahead at every evaluation, on training and validation loss alike. (b) Final validation loss against the peak learning rate (one seed per point, except 3 seeds at 6e-4). BW was not run below 6e-4.</span>

| Normalization | ms / step | Final train loss | Final validation loss | Steps to LayerNorm's final train loss | Time to that loss |
|---|---|---|---|---|---|
| LayerNorm | 90.0 | 4.111 | 4.118 | 5000 | 450 s |
| **BW, this invention** | **96.0** | **4.077 (−0.034)** | **4.083 (−0.036)** | **4284–4401 (−13%)** | **418 s (−7%)** |

Means of 3 seeds each. Final validation loss ranges over seeds: LayerNorm 4.1179–4.1185, BW 4.079–4.085. Step times are medians over 6 alternating pairs of LayerNorm and BW runs, each alone on the GPU, without LayerNorm's first run (a warm-up outlier).

- **Better training and validation loss at LayerNorm's best learning rate:** the gain (0.036 in validation loss) is about 5 times the spread of BW's seeds (0.007) and 60 times LayerNorm's (0.0006).
- **Less training time:** 6.7% more time per step, 13% fewer steps, 7% less time to LayerNorm's final loss.
- **Higher learning rates:** LayerNorm becomes unstable at 2e-3; the invention's layer still trains normally there. Its best run, at 1e-3, ends 0.058 below LayerNorm's best in validation loss (one seed).
- **Caveats:** one model size and 82M tokens. The BW settings were chosen among about 25 on the same validation set; the three seeds and the matching gain in training loss make selection noise an unlikely explanation. The step saving is measured within a schedule that decays to step 5000.

### 8.2 Character-level Shakespeare, 6 layers, width 384: forward matrices and implementation speed

**Setting:** learning rate 1.5e-3. BW on every MLP input, momentum 0.7, shrinkage 0.8. This dataset is small and every model overfits it after about 1000 steps, so only training loss is compared. LayerNorm is one seed, BW rows are means of 3 seeds.

![Figure 7](disclosure_figs/fig7_shakespeare.png)

<span style="color:#8a8a8a; font-style:italic">**Figure 7.** Step time, steps and wall time to reach LayerNorm's final training loss on Shakespeare, for LayerNorm, the invention with either forward matrix, and the same causal layer with the symmetric forward but the gradient taken through the Newton–Schulz iterations, as in IterNorm, instead of the Cholesky gradient.</span>

| Normalization | ms / step | Mean train loss vs LayerNorm | Steps to LayerNorm's final loss | Wall time to that loss |
|---|---|---|---|---|
| LayerNorm | 13.94 | 0% | 5000 | 69.7 s |
| BW, causal layer, symmetric forward, gradient through the Newton–Schulz iterations (as in IterNorm) | 21.55 | −17.1% | 4232 | 91.2 s (+30.9%) |
| BW, this invention, Cholesky forward | 15.72 | −14.6% | 4438 | 69.8 s (+0.1%) |
| **BW, this invention, symmetric forward** | **15.77** | **−17.2%** | **4214** | **66.5 s (−4.7%)** |

Per-seed steps for the symmetric forward: 4200, 4250 and 4193. Step times are synchronized 100-step blocks.

- **Either forward matrix at the same cost:** 15.72 and 15.77 ms per step, against 21.55 ms for backpropagating through the Newton–Schulz iterations.
- **In this setting the symmetric forward trains better** (5% fewer steps than the Cholesky forward) and matches the gradient through the Newton–Schulz iterations in steps, at the Cholesky layer's cost. This is the only setting where we compared the two forward matrices; the OpenWebText runs (Section 8.1) use the symmetric forward.
- **Step time of the layer, by implementation stage:** original 27.7 ms; fused passes and closed-form backward 16.8; fused normalization and faster layouts 16.1; statistics on the side stream 15.7 (Cholesky forward); symmetric forward 15.77.

### 8.3 Scope of the speed results

The wall-clock gains are modest (−4.7% and −7%) and were measured on two model sizes. The layer still costs more per step than LayerNorm: 1.13× at width 384 and 1.067× at width 768. Per layer it adds a few $N \times C \times C$ matrix products, the same order as one of the model's linear layers, plus $O(C^3)$ work on $C \times C$ matrices, which stays small while the width $C$ is much smaller than the $N$ tokens per batch. The speed contribution of the invention is that the whitening work is off the critical path and that the forward matrix's cost no longer depends on its type; it is not a guaranteed wall-clock win over LayerNorm.

---

Implementation: `nlp/nano_gpt/model.py` (`renorm_fast_whiten`, `bw_whiten="ns_chol"`); checks in `nlp/nano_gpt/check_ns_chol.py`; figures from `nlp/docs/make_disclosure_figs.py`; technical summary in `nlp/docs/bw_ns_chol.html`.
