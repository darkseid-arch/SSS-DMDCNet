# Paper mapping and completion choices

Source: Wang et al., IEEE TGRS 60, article 5116817 (2022), DOI **10.1109/TGRS.2022.3201248**. This package was prepared from the supplied article; the label SSS-DMDCNet is a repository identifier. The paper alone does not establish identity with an unavailable historical source tree. The following distinctions are necessary when interpreting results.

| Article component | Code | Implemented behavior |
|---|---|---|
| Fig. 2 / Table I | `sonar_dmdc/model.py` | Five pooled encoder stages and five upsampling decoder stages |
| Fig. 3, DMDC_Conv | `blocks.py:DynamicScale, DMDCConv` | Rates 1/3/5, input-conditioned pooled modulation, scale concatenation |
| Figs. 4-6, ARFM / CAM | `blocks.py:AdaptiveReceptiveField, ChannelAttention` | Six branches, asymmetric receptive fields, pooled gate and channel affinity |
| Fig. 7, FFAM | `blocks.py:FeatureFusionAttention` | Edge/salience reweighting and two-stream multiplicative residual fusion |
| Fig. 8 / Eq. 11, TSOM | `tree.py` | Training-confusion minimum cuts and grouped residual binary tree heads |
| Eqs. 12-16, boundary loss | `losses.py` | Ignore-aware weighted one-vs-rest BCE and SSIM |
| Section IV-C | `engine.py` | Adam, Xavier, constant-then-linear learning rate, stochastic views |
| Section IV-B | `metrics.py` | Dataset-confusion PA/MPA/MIoU/FWIoU and additional F1/PR reporting |

## Encoder and decoder

Table I gives encoder kernels `(3,1), (3,3), (5,5), (5,5), (7,7)` and decoder kernels 3/3/5/5/7 indexed by matching spatial stage. The decoder executes stages 5 down to 1. This implementation uses widths **32/64/128/256/512**, max pooling 2, BN/ReLU after ordinary convolutions, stride-one 3 x 3 transposed convolution followed by the table's convolution and separate bilinear x2 upsampling. Channel widths, deconvolution kernel/stride, activation/normalization and interpolation details are not fully specified in the article.

Four DMDC blocks form a context chain using pooled 1 x 1 channel projections between scales. Their results are added to the encoder stream before the next stage. ARFM receives each pre-addition pooled encoder skip; the fifth skip already includes the context propagated into encoder 5. FFAM fuses each decoder feature with its matching processed skip. These exact addition/projection and skip locations complete the underspecified arrows in Fig. 2. Inputs are zero-padded to a multiple of 32 and logits are cropped back; the original image dimensions are preserved.

## DMDC: dynamic context versus dynamic kernels

Each of the three branches uses a dilation-1/3/5 spatial 3 x 3 convolution followed by two 1 x 1 layers. The lower path adaptively pools to r x r, applies 1 x 1 then r x r convolution, and produces a C x 1 x 1 **input-dependent context gate**. The gate modulates spatial features, followed by 1 x 1 fusion; all branches are concatenated/compressed. A sigmoid on the gate is an added stability choice.

The prose describes generated filters; Fig. 3 depicts elementwise multiplication after global pooling and omits a fully specified per-pixel dynamic-kernel application. The supplied code follows the figure's modulation interpretation. **It is not a claim to implement an otherwise unspecified position-dependent kernel generator.** Static atrous kernels receive input-dependent modulation.

## ARFM and CAM

A 1 x 1 reduction uses `max(8,C//6)` channels. Four serial-across-branch residual paths use horizontal 1 x 3 and vertical 3 x 1 convolutions at **rates 2/3/4/5**. The other two paths are stride-one 3 x 3 average pooling with projection, and identity. The paper's prose gives these rates while Fig. 4 repeats rate 2 and has inconsistent asymmetric labels; the code follows the prose. Exact intra/inter-branch additions are specified by `forward`.

Fig. 6 depicts pooled average/max descriptors, compression, concatenation and softmax channel weighting; Eqs. 5-6 instead define a channel-affinity matrix with a learnable beta initialized to zero. The implementation explicitly **combines both descriptions**: `x + x*pooled_gate + beta*(affinity^T @ flat(x))`. The C x C affinity is normalized along its channel axis following the printed denominator. It is computed in FP32 under mixed precision, and does not allocate an HW x HW spatial matrix. This hybrid is a completion choice, not a uniquely specified article equation. Reduced widths, gate bottleneck and residual combination are choices.

## FFAM

Low-resolution wording is inconsistent with the figure's spatial shapes; `low` here means the encoder skip at the current fusion resolution and `high` the decoder semantic feature, resized if necessary. Two asymmetric paths `(1,k)->(k,1)` and `(k,1)->(1,k)` create edge scores. Channel maximum supplies the W,H,1 pooling term shown in Fig. 7; the prose's GAM/GMP names differ. A sigmoid reweights the low feature. Separate 3 x 3 reductions are multiplied, restored by two 1 x 1 branches and added to each stream, then concatenated/compressed. **k=7**, reduction width C//2 (at least 8), one asymmetric pair per orientation, BN/ReLU placement and sigmoid are explicit choices; Fig. 7 and Eqs. 9-10 do not specify identical operation counts.

## TSOM and leakage prevention

The article simultaneously describes **five categories, a 6 x 6 confusion matrix, five graph vertices and five tree nodes**. This package resolves that as background plus five foreground classes: six leaves and five internal binary nodes. Background is separated at a fixed root; symmetrized confusion `Aij+Aji` is used for exact recursive minimum cuts among foreground labels. Strongly confused labels tend to remain in the same deeper subtree. This is a specific resolution, not proof of the original tree convention.

Exact cuts enumerate bipartitions deterministically, fixing the smallest class to the left and breaking tied costs lexicographically. Up to 12 foreground classes are supported; the paper default has five. At five foreground classes enumeration is small. The article does not provide a calibration dataset, warmup, refresh rule, cut tie policy, normalized-vs-raw counts or exact leaf scoring. Here:

1. Train the coarse decoder for five epochs; TSOM is inactive.
2. Evaluate the first 64 entries of the **training manifest only**, with 256 resizing and original-size probability interpolation. Count raw valid pixels; validation/test labels never enter topology construction.
3. Build the fixed background root and recursive foreground cuts once. Save calibration paths, counts and topology in `tree_calibration.json`.
4. Activate a fixed-size set of 32-group residual transform nodes, width 64, all already registered with the optimizer. Each node uses a parent-feature plus root residual, then predicts two branch log probabilities. Sum each class's path log probabilities and add them to coarse logits.

The 32 groups implement the ResNeXt-style grouped transform interpretation; they are not 32 independent full networks. The input is coarse softmax probability projected to tree channels. The coarse-logit residual and exact node/head layout complete the missing output specification. Tree node indexing is parent-before-child, and all topology buffers/activation are in checkpoints. No parameters are replaced after optimizer creation. Only tree-active epochs are eligible for best validation checkpoint selection. Warmup epochs still save `last.pt`. Inference needs no labels or confusion recomputation.

## Boundary loss and ignored labels

The article combines WBCE and SSIM but leaves alpha, gamma, neighborhood size and several multiclass details unspecified. Its printed WBCE lacks the minimizing negative sign and normalizes only by a boundary term that can vanish. This implementation uses:

* Softmax mutually exclusive probabilities with **negative base-2 one-vs-rest binary cross-entropy**, averaged over channels and valid boundary weights.
* `weight=1+gamma*abs(local_mean(one_hot)-one_hot)`, alpha=0.5, gamma=5, boundary box window=31.
* Per-class local SSIM, box window=11, C1=0.01^2 and C2=0.03^2, combined as `alpha*WBCE+(1-alpha)*(1-SSIM)`.

Local means, variances and covariances use only valid support; losses use valid center pixels. Image-edge support is normalized rather than treated as labeled zero padding. An all-ignored batch returns differentiable zero. Class 0 is a genuine supervised background. Two-class binary experiments use two softmax channels and the same loss extension. A Gaussian SSIM kernel, the paper's unclear neighborhood expression, and division by boundary-only weights are not silently substituted or claimed identical. There is no auxiliary coarse loss.

## Training and evaluation choices

Paper settings retained: 256 training crops, batch 16 in the paper profile, 300 epochs, Adam, lr=1e-4 through epoch 120 then linear steps ending at 1e-5 on epoch 300, Xavier kernels and constant biases. Completion choices: zero bias, Adam defaults, weight decay 0, gradient clip 1, seed 42, FP32, flips/quarter rotations/scales 0.8..1.2, five random views per image and unspecified BN settings. The batch-2 GPU profile is a convenience profile with unchanged widths, not a claim about the paper's training run or measured hardware capacity.

Validation/test accumulate one confusion matrix across complete images. PA is total accuracy; MPA is mean defined class recall; MIoU averages classes with nonzero union; FWIoU uses target frequencies. Background is included. Undefined per-class metrics become JSON null and are excluded from their macro mean. Foreground PR uses 101 fixed thresholds on the sum of foreground probabilities, not separate five-class PR curves or AP. Tiled Hann blending, original-size output, class palette and evaluator details are implementation choices; compare using a fixed protocol.

There are no trained weights, runtime benchmarks, verified accuracy numbers or evidence that this preparation reproduces the article's tables. Static review does not establish numerical correctness; execute the supplied checks and controlled experiments on the training machine before relying on results.
