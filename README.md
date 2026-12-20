# Gaussian-Codebook VAEs for Approximately Discrete Latent Representations

**An exploratory study of hard Gaussian-component assignment in variational autoencoders**

*Research note · December 2026 · Status: exploratory study concluded*

## Abstract

Many physical and semantic processes are neither strictly discrete nor entirely continuous. A robot may execute one of a finite set of movement intentions, for example, while the physical realization varies continuously with speed, terrain, payload, and other factors. This study investigates a variational autoencoder with a learnable codebook of Gaussian distributions, intended to capture such approximately discrete latent structure. Instead of quantizing the latent vector supplied to the decoder, each encoder posterior is assigned to the Gaussian prior component that minimizes the analytical Kullback–Leibler (KL) divergence. Reconstruction uses the original continuous posterior sample. The resulting objective is a hard-assignment variational bound for a VAE with a Gaussian-mixture prior. We compare the formulation against a standard VAE, VQ-VAE, and a full-mixture-prior VAE (GMVAE baseline) on synthetic five-mode distributions, both directly observed in two dimensions and transformed into noisy, nonlinear 32-dimensional observations. Random initialization produces poor component allocation in the hard-assignment model. VAE pretraining followed by K-means and Gaussian moment matching resolves the observed allocation failure. With analogous warm-starting, both Gaussian-mixture models produce similar results. No clear advantage in generation quality, parameter efficiency, or training efficiency has been established. The study is therefore retained as an experimental investigation rather than a claim of a novel or superior architecture.

## 1. Motivation and research question

A conventional VAE [1] represents observations through continuous latent distributions. A VQ-VAE [2] instead introduces a finite vocabulary of latent embeddings, providing a discrete bottleneck that can be useful for token-based prediction. A deterministic codebook, however, does not explicitly represent the distribution of realizations associated with each code.

The motivating distinction is between **what is being executed** and **how it is executed**:

| Domain | Approximately discrete factor | Continuous variation |
| --- | --- | --- |
| Robot locomotion | Walking, trotting, turning | Stride length, speed, physical disturbances |
| Manipulation | Grasp or motion primitive | Orientation, force, displacement |
| Handwriting | Character identity | Stroke shape, slant, scale |
| Speech | Phonetic category | Pronunciation, pitch, accent |

These examples are motivating applications, not evaluated datasets. Some physical factors are predictable from context rather than irreducible noise; the present model does not distinguish these cases or model temporal dynamics.

The original hypothesis was that a learnable probabilistic vocabulary could preserve continuous within-category variation while exposing a reusable discrete index. Shared distribution parameters might also simplify downstream prediction of intentions. The narrower question examined here is:

> Can hard assignment of encoder posteriors to learned Gaussian components provide a useful inductive bias or optimization advantage over full-mixture VAE training when latent structure is approximately discrete?

The model is not intended as a universal replacement for continuous VAEs. In particular, we do not assume that every continuous dataset should admit a meaningful discrete vocabulary, nor that the number of meaningful semantic categories must equal the configured codebook size.

## 2. Related work and scope of originality

The VAE framework [1] provides stochastic variational inference and Gaussian reparameterization. VQ-VAE [2] provides learnable discrete embeddings. Gaussian-mixture VAEs [3] and Variational Deep Embedding (VaDE) [4] already establish Gaussian-mixture latent priors for generative clustering. GM-VQ [5] also investigates probabilistic vector quantization with Gaussian-mixture structure and adaptive variances. Analytical approximations to KL divergence involving Gaussian mixtures have a longer history [6].

Consequently, the generative model in this study is **not a new family of latent distributions**. Its distinguishing feature relative to the implemented full-mixture baseline is a particular training objective: matching a continuous Gaussian posterior to a single learned Gaussian component by minimum forward KL. The baseline called *GMVAE* in the experiments is a simplified VAE with a uniform learned diagonal-Gaussian mixture prior, not a reproduction of every architectural detail of [3] or [4].

The hard-assignment formulation follows from standard variational reasoning. A comprehensive novelty search for this exact training rule was not completed; no claim of priority or publishable novelty is made.

## 3. Mathematical formulation

### 3.1 Generative model and probabilistic codebook

Let $k$ denote a categorical latent variable, $z$ a continuous latent vector, $x$ an observation, and $K$ the codebook size. Define

$$
\mathcal C=\{(e_k,S_k)\}_{k=1}^{K},\qquad
p(k)=\pi_k=\frac{1}{K},\qquad
p_k(z)=p(z\mid k)=\mathcal N(z;e_k,S_k).
$$

Here $e_k$ and $S_k$ are learned rather than supplied as category labels or prototypes. Initially, the codebook size is fixed and covariances are diagonal. The generative process is

$$
p_\theta(x,z,k)=p_\theta(x\mid z)p_k(z)p(k),
\qquad p(z)=\frac{1}{K}\sum_{k=1}^K p_k(z).
$$

The category selects a distribution, while a continuous draw from that distribution specifies a realization. Unlike a deterministic VQ code, this can express directional variation within a category. It is the same generative family as the full-mixture baseline.

### 3.2 Continuous posterior and hard distribution assignment

The encoder produces

$$
q_\phi(z\mid x)=\mathcal N(\mu_\phi(x),\Sigma_\phi(x)),
\qquad \Sigma_\phi(x)=\operatorname{diag}(\sigma_\phi^2(x)).
$$

Define the forward KL to component $j$ as $d_j(x)=D_{\mathrm{KL}}(q_\phi(z\mid x)\Vert p_j(z))$. With diagonal codebook covariance $S_j=\operatorname{diag}(s_j^2)$, it is available in closed form:

$$
d_j(x)=\frac12\sum_{l=1}^d\left[
\log\frac{s_{j,l}^2}{\sigma_l^2}+
\frac{\sigma_l^2+(\mu_l-e_{j,l})^2}{s_{j,l}^2}-1
\right].
$$

The component is selected using

$$
k^*(x)=\arg\min_j d_j(x).
$$

Crucially, the selected component does **not** replace the posterior mean. Reconstruction uses the ordinary reparameterization trick:

$$
z=\mu_\phi(x)+\sigma_\phi(x)\odot\epsilon,\qquad
\epsilon\sim\mathcal N(0,I),\qquad \hat{x}=D_\theta(z).
$$

The code index affects the regularizer during training and selects a prior distribution during generation. It is not a hard information bottleneck for reconstruction. An index requires only $\lceil\log_2 K\rceil$ bits in a fixed-length representation, but that does not describe the information capacity of the continuous posterior. In particular, the architecture does not establish a compression or neural-network parameter-count advantage over GMVAE.

### 3.3 Learning a prior distribution from multiple posteriors

For fixed encoder posteriors $q_i=\mathcal N(\mu_i,\Sigma_i)$ and fixed assignments $C_k$, the optimal Gaussian component minimizes

$$
\min_{e_k,S_k}\;\frac{1}{N_k}\sum_{i\in C_k} D_{\mathrm{KL}}(q_i\Vert p_k),
\qquad N_k=|C_k|.
$$

Equivalently, it minimizes the cross-entropy of the aggregate posterior assigned to that component. Differentiating with respect to the mean and covariance, or applying moment matching, gives

$$
e_k^*=\frac{1}{N_k}\sum_{i\in C_k}\mu_i,
$$

$$
S_k^*=\frac{1}{N_k}\sum_{i\in C_k}
\left[\Sigma_i+(\mu_i-e_k^*)(\mu_i-e_k^*)^\top\right].
$$

The implemented diagonal covariance uses the diagonal of this expression. This is the law of total covariance: the first term captures average posterior uncertainty; the second captures variation among posterior means. These quantities need not individually correspond to calibrated physical uncertainty.

If the posterior mean were snapped to $e_k$ before sampling, the second term would disappear for the actual quantized posterior. Retaining the continuous mean lets the decoder learn variation across observations within the same component. The same identity provides an analytical initialization rule for the codebook.

### 3.4 Derivation of the hard variational bound

For a Gaussian-mixture prior, the ordinary negative evidence lower bound (negative ELBO) is

$$
\mathcal L_{\mathrm{mix}}(x)=\mathcal R(x)+D_{\mathrm{KL}}(q_\phi(z\mid x)\Vert p(z)),
\qquad \mathcal R(x)=-\mathbb E_{q_\phi}[\log p_\theta(x\mid z)].
$$

The KL to a mixture generally has no elementary closed form. Since $p(z)=\sum_j\pi_jp_j(z)\geq\pi_kp_k(z)$, it follows that

$$
D_{\mathrm{KL}}(q\Vert p)\leq D_{\mathrm{KL}}(q\Vert p_k)-\log\pi_k.
$$

Thus the best hard choice minimizes $d_k(x)-\log\pi_k$. With uniform mixture weights this reduces to the minimum-KL rule, and the complete negative bound becomes

$$
\boxed{\mathcal L_{\mathrm{hard}}(x)=\mathcal R(x)+\min_k d_k(x)+\log K.}
$$

The implementation minimizes $\mathcal R(x)+\beta\min_k d_k(x)$, omitting the constant $\log K$. All reported experiments use $\beta=1$. The complete negative ELBO is recovered by adding $\log K$; changing $\beta$ changes the regularization trade-off.

An equivalent derivation uses the augmented variational posterior $q(z,k\mid x)=q_\phi(z\mid x)\,\delta_{k,k^*(x)}$ in the joint latent model. Its KL to the joint prior is $d_{k^*}-\log\pi_{k^*}$. This establishes the validity of the bound without requiring a straight-through estimator.

### 3.5 Relation to full-mixture training

For identical encoder, decoder and prior parameters, the exact expected objectives satisfy

$$
-\log p_\theta(x)\leq\mathcal L_{\mathrm{mix}}(x)\leq\mathcal L_{\mathrm{hard}}(x).
$$

The gap is exactly

$$
\begin{aligned}
\Delta(x)&=\mathcal L_{\mathrm{hard}}(x)-\mathcal L_{\mathrm{mix}}(x)\\
&=\mathbb E_{q_\phi(z\mid x)}[-\log p(k^*(x)\mid z)],\\
p(k\mid z)&=\frac{\pi_kp_k(z)}{\sum_j\pi_jp_j(z)}.
\end{aligned}
$$

It is nonnegative and becomes small when the posterior's probability mass lies where one selected component dominates. It increases when component membership is ambiguous, either because components overlap or because a posterior spans several components. This is an implicit preference for decisive assignment even without a separate overlap penalty.

Over a shared parameter space the global infimum of the full-mixture objective is therefore no greater than the infimum of the complete hard objective. This does not dictate the ordering of independently trained checkpoints, reconstruction error, or finite-sample generation quality. The hard formulation trades bound tightness for closed-form KL computation and explicit assignment.

### 3.6 Why mixture weights are fixed

If $\pi_k$ were learned, the additional cost $-\log\pi_{k^*}$ would favor frequently used components. For fixed assignments, its optimum is $\pi_k=N_k/N$, and the average cost is the entropy $H(K)$ of the assignments. This can discourage redundant splitting but can also reinforce premature component collapse.

With uniform weights, splitting a group cannot increase its optimally fitted Gaussian KL, since the new components could reproduce the old one. There is no extra assignment cost for using available components. The aim here is to investigate a useful fixed-size vocabulary, not to estimate the minimum number of semantic categories. Multiple components may represent one broader category. Uniform prior weights do not guarantee uniform actual assignments, and sampling uniformly from unused or poorly learned components can harm generation.

We retain fixed weights, permit overlapping components, and do not explicitly enforce uniform utilization or category separation. Overlap or separation alone cannot establish whether the true underlying process is discrete: a continuous representation can be partitioned artificially, and truly discrete causes can have overlapping observations.

## 4. Architecture and training

```mermaid
flowchart TD
    X[Observation x] --> E[Encoder]
    E --> Q[Posterior mean and log-variance]
    Q --> S[Reparameterized continuous sample z]
    S --> D[Decoder]
    D --> R[Reconstruction NLL]
    C[Learned Gaussian codebook] --> A[Compute KL to every component]
    Q --> A
    A --> H[Select minimum-KL component]
    H --> L[Selected Gaussian KL]
    R --> T[Total training loss]
    L --> T
```

During backpropagation the component index is treated as fixed. Gradients from the selected KL reach the encoder and the selected codebook parameters; reconstruction gradients flow through the posterior sample. The assignment itself is not differentiated. At a tie the objective is nonsmooth, but away from ties the selected branch gives the gradient of the minimum. No VQ commitment loss or straight-through estimator is required for this model.

The codebook is implemented using trainable mean and log-variance tensors of shape $K\times d$. The decoder specifies a fixed-variance Gaussian likelihood:

$$
p_\theta(x\mid z)=\mathcal N(D_\theta(z),\sigma_{\mathrm{obs}}^2I).
$$

The reconstruction NLL is summed over observation dimensions and averaged across examples. The Gaussian density can exceed one; negative continuous-data NLL values are therefore valid.

### 4.1 Initialization failure and warm-start strategy

The original model initialized five means close to zero with unit covariances. At the start of training, the components were highly overlapping and only the selected component received a direct KL gradient for each observation. This can reinforce early assignments, merge distinct modes into a wide Gaussian, and leave another component underused or redundant. In contrast, full-mixture training distributes gradients according to component responsibilities.

The revised training pipeline preserves the original objective:

1. Pretrain the encoder and decoder as a standard VAE for 20 epochs, retaining the best validation checkpoint.
2. Collect posterior means and variances on the training set only.
3. Run K-means on the posterior means with $K=5$ and initialize each component by the moment-matching equations in Section 3.3.
4. Fine-tune the complete model with its original hard-assignment KL, selecting the best validation checkpoint.

The full-mixture baseline is subsequently given the same warm-start procedure. The two implementations pretrain independently; they do not clone the exact same pretrained parameter tensors.

No soft-to-hard annealing, learned mixture weights, utilization loss, or explicit category-separation loss is used in the reported experiments.

### 4.2 Sampling

For unconditional generation, choose $k$ uniformly, sample from $\mathcal N(e_k,S_k)$, and decode. The experiments also add observation noise with standard deviation 0.1 to the decoder mean. Both Gaussian-mixture variants use the same generative procedure. Color labels in generated scatter plots indicate the sampled component, not the original ground-truth category; permutation of the labels is immaterial.

## 5. Synthetic benchmark

### 5.1 Known latent structure

Ground-truth categories are sampled uniformly from five possibilities. A sample is generated as

$$
z_{\mathrm{true}}=m_c+\alpha\operatorname{diag}(\sqrt{v_c})\epsilon,
\qquad c\sim\operatorname{Cat}(1/5),\quad\epsilon\sim\mathcal N(0,I_2).
$$

Here $m_c$ is a fixed true center, $v_c$ the vector of base variances, and $\alpha$ a scalar controlling the amount of variability. The true covariance is $\alpha^2\operatorname{diag}(v_c)$.

| Category | Mean $m_c$ | Base variance $v_c$ |
| --- | --- | --- |
| 0 | (-3, -3) | (0.64, 0.04) |
| 1 | (-3, 3) | (0.04, 0.64) |
| 2 | (0, 0) | (0.25, 0.25) |
| 3 | (3, -3) | (0.81, 0.09) |
| 4 | (3, 3) | (0.09, 0.81) |

![Ground-truth latent categories at alpha=0.5 and an example nonlinear observation](figures/dataset_preview.png)

*Figure 1. Synthetic latent structure and one 32-dimensional observation. The directional covariances deliberately distinguish this task from modeling only five point prototypes.*

### 5.2 Two observation views

- **Direct (2D):** $x=z_{\mathrm{true}}$, with no extra observation noise. This is a diagnostic experiment in native observation coordinates.
- **Nonlinear (32D):** $x=f_{\mathrm{frozen}}(z_{\mathrm{true}})+\eta$, where $f_{\mathrm{frozen}}$ is a fixed random tanh MLP of dimensions 2 → 64 → 64 → 32, and $\eta\sim\mathcal N(0,0.1^2I)$.

The map is shared across all variability levels and splits. The two views use paired latent samples; labels and noise draws are reused across variability levels within each split. Ground-truth labels, coordinates and covariance are retained for evaluation only, never passed to the training objective.

### 5.3 Actual configuration

| Setting | Value |
| --- | --- |
| Training / validation / test | 10,000 / 2,000 / 2,000 per condition |
| Configured variability levels | 0.25, 0.5, 1.0 |
| Results analyzed here | 0.5 and 1.0 |
| Ground-truth and learned latent dimensions | 2 |
| Codebook / mixture size | 5 |
| Encoder / decoder hidden widths | 128, 64 / 64, 128 (ReLU) |
| Optimizer / learning rate | AdamW / 0.001 |
| Batch size | 128 |
| VAE and mixture KL weight | 1.0 |
| VQ-VAE commitment weight | 0.25 |
| Gaussian decoder observation std. | 0.1 |
| Fine-tuning budget / early-stopping patience | Up to 100 epochs / 15 epochs (mixture models) |
| Warm-start pretraining budget | 20 epochs |
| Dataset and model seeds | 0 (one configured run per condition) |
| Generated samples | 5,000 per mixture-model plot |

A broader study of purely discrete data ($\alpha=0$), substantially overlapping modes, and intrinsically continuous data without a categorical cause was proposed but not completed. The available generator supports additional nonnegative alpha levels but does not implement the purely continuous negative-control distribution.

## 6. Baselines and evaluation protocol

| Model | Reconstruction latent | Prior / regularization |
| --- | --- | --- |
| VAE | Continuous Gaussian posterior sample | Fixed standard-normal prior; analytical KL |
| VQ-VAE | Nearest deterministic embedding | Reconstruction, codebook and commitment losses |
| Full-mixture VAE (GMVAE) | Continuous Gaussian posterior sample | Learned uniform Gaussian mixture; one-sample Monte Carlo KL |
| Gaussian-codebook VAE (proposal) | Continuous Gaussian posterior sample | Same mixture family; analytical KL to a single selected component |

The primary comparison is between the two mixture variants, because their encoder, decoder and prior parameterizations have the same capacity. VQ-VAE has a genuinely discrete reconstruction bottleneck and is not capacity-matched in information terms. Its loss is also different; total VQ-VAE and VAE losses should not be directly ranked.

Reported evidence consists of generated-sample scatter plots, reconstruction NLL, variational losses and proposal assignment counts. Nonlinear observations are projected onto a PCA basis fitted on training observations only; the same basis is used for the corresponding held-out and generated samples. The 32D plots at alpha 0.5 retain approximately 98.6% of training variance in their first two principal components. Even so, a two-dimensional projection is not a full distributional test. Plots may contain unequal sample counts and independently determined axis limits.

## 7. Experimental results

### 7.1 Initial baselines: alpha = 0.5

| Model | Direct observations | Nonlinear observations (PCA) |
| --- | --- | --- |
| VAE | ![VAE direct generation](figures/vae_alpha05_2d.png) | ![VAE nonlinear generation](figures/vae_alpha05_32d.png) |
| VQ-VAE | ![VQ-VAE direct generation](figures/vqvae_alpha05_2d.png) | ![VQ-VAE nonlinear generation](figures/vqvae_alpha05_32d.png) |

*Figure 2. Standard VAE and deterministic-codebook baselines.*

The standard VAE generates substantial probability mass between the true modes. VQ-VAE recovers the approximate cluster centers, but the observed within-cluster spread is largely limited to the added isotropic decoder noise. With one embedding per category, it does not reproduce the directional variation of the data. This is consistent with the original motivation for a distribution-valued vocabulary, rather than evidence that every VAE or VQ-VAE would fail under different capacity and likelihood settings.

### 7.2 Randomly initialized mixture models: alpha = 0.5

| Model | Direct observations | Nonlinear observations (PCA) |
| --- | --- | --- |
| GMVAE | ![Random GMVAE direct](figures/gmvae_random_alpha05_2d.png) | ![Random GMVAE nonlinear](figures/gmvae_random_alpha05_32d.png) |
| Proposal | ![Random proposal direct](figures/proposal_random_alpha05_2d.png) | ![Random proposal nonlinear](figures/proposal_random_alpha05_32d.png) |

*Figure 3. Original random-initialization experiments.*

The proposal has a characteristic failure: one component spans two ground-truth modes, creating a bridge of spurious samples, while two components occupy the central mode. This occurs in both observation views. GMVAE captures the five modes more successfully but still produces off-mode samples. All five proposal components are eventually active, showing why simply checking for dead codes is not enough.

| View | GMVAE negative ELBO | Proposal reported loss | Proposal complete hard bound | Proposal test assignment counts |
| --- | ---: | ---: | ---: | --- |
| Direct 2D | 1.735 | 0.495 | 2.104 | [395, 206, 199, 408, 792] |
| Nonlinear 32D | -22.791 | -23.976 | -22.367 | [203, 408, 802, 201, 386] |

The imbalanced counts are consistent with merging and subdividing categories, though the true category-to-code confusion matrix was not calculated. The complete hard bound is obtained by adding $\log 5\approx1.60944$ to the reported loss. Despite apparently lower uncorrected loss, the proposal is worse on this corrected comparison and on the generation plots.

### 7.3 Warm-started mixture models: alpha = 0.5

| Model | Direct observations | Nonlinear observations (PCA) |
| --- | --- | --- |
| GMVAE | ![Warm GMVAE direct](figures/gmvae_warm_alpha05_2d.png) | ![Warm GMVAE nonlinear](figures/gmvae_warm_alpha05_32d.png) |
| Proposal | ![Warm proposal direct](figures/proposal_warm_alpha05_2d.png) | ![Warm proposal nonlinear](figures/proposal_warm_alpha05_32d.png) |

*Figure 4. Both mixture models after VAE pretraining and K-means/moment-matched initialization.*

The earlier allocation failure is no longer apparent. Both models recover all five visible modes and much of the anisotropic within-category variability. No additional separation or utilization regularization was necessary in these runs.

**Held-out numerical results (nats per observation; lower is better):**

| Metric | Direct GMVAE | Direct proposal | Nonlinear GMVAE | Nonlinear proposal |
| --- | ---: | ---: | ---: | ---: |
| Reported test loss | 1.603 | -0.060 | -22.906 | -24.519 |
| Reconstruction NLL | -1.730 | -1.774 | -27.559 | -27.578 |
| Reported KL | 3.333 | 1.714 | 4.653 | 3.060 |
| KL including categorical constant where applicable | 3.333 | 3.323 | 4.653 | 4.669 |
| Complete negative variational bound | 1.603 | **1.549** | -22.906 | **-22.910** |
| Best fine-tuning epoch | 47 | 75 | 20 | 40 |

Values are transcribed from the reported single-run logs and rounded. The GMVAE bound uses a Monte Carlo estimate; the proposal bound uses the analytical component KL plus the constant, so these are different bounds evaluated at separately optimized checkpoints. They are not direct estimates of a common held-out likelihood. The proposal's nominal difference of 0.054 nats in 2D and 0.004 nats in 32D does not establish a statistically meaningful advantage. GMVAE reached its best validation checkpoint earlier in these runs, but wall-clock time was not measured.

**Proposal code utilization on the 2,000-example test set:**

| View | Code 0 | Code 1 | Code 2 | Code 3 | Code 4 | Perplexity (approx.) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct 2D | 408 | 405 | 406 | 386 | 395 | 4.999 |
| Nonlinear 32D | 386 | 395 | 408 | 406 | 405 | 4.999 |

Perplexity is $\exp(-\sum_k f_k\log f_k)$, where $f_k$ is the empirical assignment frequency. The balanced counts and visual generation results indicate successful utilization on this benchmark. They do not by themselves prove semantic identifiability or general robustness.

### 7.4 Greater within-category variation: alpha = 1.0

| Model | Direct observations | Nonlinear observations (PCA) |
| --- | --- | --- |
| GMVAE | ![GMVAE alpha 1 direct](figures/gmvae_warm_alpha1_2d.png) | ![GMVAE alpha 1 nonlinear](figures/gmvae_warm_alpha1_32d.png) |
| Proposal | ![Proposal alpha 1 direct](figures/proposal_warm_alpha1_2d.png) | ![Proposal alpha 1 nonlinear](figures/proposal_warm_alpha1_32d.png) |

*Figure 5. Corrected, matched alpha=1.0 visual comparison, both warm-started.*

Both models continue to represent five modes and the nonlinear, curved cluster geometry. The proposal appears to overestimate horizontal variation in the upper-right direct-2D cluster relative to GMVAE; the nonlinear projections are visually similar. No reliable numerical ranking is available for this variability level in the archived results. In particular, the numerical losses in Section 7.3 belong to alpha 0.5, not alpha 1.0.

## 8. Discussion

The results support the practical motivation for Gaussian components on this deliberately mixture-generated dataset. They also demonstrate that appropriate initialization is important: matching the starting representation and fitting a distribution to each initial cluster markedly improves generation. This is not surprising given the classical Gaussian-mixture prior, but it is a useful check of the implementation and the theoretical argument.

The hard objective has a closed-form KL and eliminates the Monte Carlo sampling variance of that term conditional on a fixed input and parameters. It does not remove stochastic reconstruction gradients or minibatch variation. Both current implementations compare all components with each example and have $O(BKd)$ component-comparison complexity for batch size $B$, latent dimension $d$, and codebook size $K$. Both have identical numbers of trainable network and mixture parameters. Consequently, analytical tractability alone does not establish faster training, better sample efficiency, or lower memory use. A full-mixture estimator may also use variance reduction (for example, evaluating Gaussian posterior entropy analytically) rather than the one-sample estimator implemented here.

The experiments are consistent with the bound-gap derivation: if components are sufficiently distinct, hard and full-mixture objectives are close. The bound gap itself was not measured. Hard assignment may additionally introduce optimization difficulty at early training stages, whereas soft mixture responsibilities can move several components together.

### Limitations and unresolved issues

- The synthetic data favors Gaussian-mixture models by construction; generalization to realistic semantic or robot-action distributions is untested.
- There are no multi-seed confidence intervals, no common full-mixture ELBO evaluation across both final models, no held-out likelihood estimate, and no measured distributional distance (such as sliced Wasserstein distance or MMD).
- ARI, NMI, per-category covariance errors, and the true-label/code confusion matrix were not computed. Visual recovery and usage are not substitutes for these metrics.
- Direct data has no added observation noise, while all plotted generated samples include 0.1 standard deviation of decoder noise. This is a meaningful contribution to narrow cluster widths. The nonlinear view does include observation noise of that scale. Matching the likelihood or separately plotting decoder means would improve interpretation.
- The two warm-started models were independently pretrained, rather than cloned from an identical initial checkpoint. The comparison also uses different stopping epochs and stochastic loss estimates.
- Joint scaling of posterior and codebook distributions, compensated by the decoder, leaves the idealized KL and reconstruction objective unchanged. The implementation uses log-variance clamping and AdamW, but no explicit global scale-identification constraint. Neither absolute latent covariance nor raw latent coordinates can be interpreted as calibrated physical variability without additional identification assumptions.
- Codebook size equals the true category count in these runs. Neither automatic category-count discovery nor behavior under severe overlap or inherently continuous data was demonstrated.
- The study does not evaluate real robot dynamics, downstream token prediction, compression, or actual parameter savings.

## 9. Conclusion and decision to conclude the study

This investigation independently arrived at a Gaussian-mixture-prior VAE with hard minimum-KL component assignment. The formulation has a clear mathematical interpretation, an analytical Gaussian KL, and a straightforward moment-matching initialization. It learns convincing approximately discrete representations on the tested synthetic data after warm-starting.

However, the original idea of modeling discrete intent with continuous execution variability is already supported by Gaussian-mixture VAEs. Once the full-mixture baseline is initialized comparably, the observed performance is similar. The proposed objective is a looser variational bound for the same generative model, and no compelling empirical advantage has been established.

**Decision:** conclude this exploratory architecture study rather than continue modifying the model solely to outperform the baseline. Preserve the derivations, implementations, and positive and negative results. This is a practical research prioritization decision, not a proof that hard assignment has no useful applications or that there is no remaining research opportunity.

If a concrete downstream application later demands explicit distribution indices or analytical KL, the natural follow-up would be paired, multi-seed training from identical checkpoints, with common likelihood and distribution metrics, gradient-variance and wall-clock measurements, and a controlled sweep of component overlap and model size. Until such an application or measurable advantage emerges, the full-mixture VAE remains a sufficient candidate for the original modeling motivation.

## 10. Reproduction notes

The study uses the existing Python scripts in the project repository:

| Script | Purpose |
| --- | --- |
| `dataset.py` | Generate paired synthetic observations and latent ground truth |
| `vae_test.py` | Standard VAE baseline |
| `vq_vae_test.py` | VQ-VAE baseline |
| `gmvae_test.py` | Full-mixture baseline; `--warm-start` enables pretraining |
| `proposal_test.py` | Hard Gaussian-codebook VAE with warm-start initialization in the final version |

Dependencies include PyTorch, scikit-learn and Matplotlib. To run the existing scripts:

```bash
python vae_test.py
python vq_vae_test.py
python gmvae_test.py --warm-start
python proposal_test.py
```

**Important:** the archived final mixture scripts select `alpha_key = "alpha_1"`, while the ordinary VAE and VQ-VAE scripts select `"alpha_0.5"`. Set the corresponding `alpha_key` in both mixture scripts to `"alpha_0.5"` when reproducing the matched earlier experiments. The original randomly initialized proposal was a previous script revision without the pretraining and initialization stages. Exact checkpoint reproduction is not guaranteed by a fixed seed alone, especially on GPU. The figures shipped with this note are copied from the previously generated experiment outputs; no training was rerun for this write-up.

## References

1. Kingma, D. P., and Welling, M. (2013/2014). *Auto-Encoding Variational Bayes.* [arXiv:1312.6114](https://arxiv.org/abs/1312.6114).
2. van den Oord, A., Vinyals, O., and Kavukcuoglu, K. (2017). *Neural Discrete Representation Learning.* [NeurIPS 2017](https://arxiv.org/abs/1711.00937).
3. Dilokthanakul, N., et al. (2016). *Deep Unsupervised Clustering with Gaussian Mixture Variational Autoencoders.* [arXiv:1611.02648](https://arxiv.org/abs/1611.02648).
4. Jiang, Z., et al. (2017). *Variational Deep Embedding: An Unsupervised and Generative Approach to Clustering.* [IJCAI 2017](https://doi.org/10.24963/ijcai.2017/273).
5. Yan, M., Wu, J., Shah, R., and Liu, D. (2024). *Gaussian Mixture Vector Quantization with Aggregated Categorical Posterior.* [arXiv:2410.10180](https://arxiv.org/abs/2410.10180).
6. Hershey, J. R., and Olsen, P. A. (2007). *Approximating the Kullback Leibler Divergence Between Gaussian Mixture Models.* [ICASSP 2007](https://doi.org/10.1109/ICASSP.2007.366913).
