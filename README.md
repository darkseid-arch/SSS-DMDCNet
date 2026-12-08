# SSS-DMDCNet

PyTorch code accompanying **Fused Adaptive Receptive Field Mechanism and Dynamic Multiscale Dilated Convolution for Side-Scan Sonar Image Segmentation**.

Zhen Wang, Shanwen Zhang, Lutz Gross, Chuanlei Zhang and Buhong Wang. *IEEE Transactions on Geoscience and Remote Sensing*, volume 60, article 5116817, 2022. [Paper DOI](https://doi.org/10.1109/TGRS.2022.3201248).

The package includes a five-stage encoder-decoder, dynamic multiscale dilated convolution (**DMDC_Conv**), adaptive receptive fields (**ARFM_Block**), feature fusion attention (**FFAM_Block**) and training-confusion-guided tree optimization (**TSOM**). Weighted binary cross-entropy and structural similarity form the boundary loss. GPU training, complete checkpoint resume, original-size sliding-window evaluation and image prediction are included. Source and documentation are English.

**SSS-DMDCNet is a descriptive repository name.** This code was prepared from the supplied article. Widths, dynamic filtering, channel attention, tree construction and multiclass loss require completion choices, recorded in [implementation notes](docs/IMPLEMENTATION.md). Historical-source identity and reproduced paper scores are not asserted. No trained weights are bundled, and no model or GPU computation was run during preparation.

## Real sonar imagery demo

Open [demo.html](demo.html) after downloading. Five embedded, real sonar examples from **Figure 9** show aircraft, ship, car, human-body and mine imagery. The result panel stays empty until you load an actual prediction. The offline viewer supports example selection, your own image, prediction overlay, opacity control and comparison export; it performs no neural inference and computes no accuracy scores. See [DEMO.md](DEMO.md) and [image provenance](assets/real_imagery/README.md).

## Install on the GPU machine

Use Python 3.11 and a CUDA-enabled PyTorch build compatible with your NVIDIA driver. Create a virtual environment, install PyTorch using the [official installer](https://pytorch.org/get-started/locally/), then install the remaining dependencies:

```bash
python -m venv .venv
# Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# Install the CUDA PyTorch wheel selected for your platform first.
python -m pip install -r requirements-gpu.txt
python gpu.py doctor
```

No torchvision, custom CUDA extension, external backbone or automatic weight download is required. `requirements.txt` declares an API range; a complete hardware/software compatibility matrix has not been tested. See [GPU.md](GPU.md).

## Prepare your data

The article describes a 3,150-image collection with five foreground categories. The full collection, exact split membership and pixel annotations were not included with the supplied PDF. Obtain the original images and labels under their applicable terms. The five publication crops in this repository are qualitative demo inputs, not training data or a benchmark split.

Use integer masks with **0 background, 1 aircraft, 2 ship, 3 car, 4 human body, 5 mine, 255 ignore**. A manifest is a nonempty JSON list:

```json
[{"image":"../images/scene01.png","mask":"../masks/scene01.png","group":"original-scene01"}]
```

Paths resolve relative to the manifest. `group` identifies the original source scene before cropping; keep groups disjoint across train, validation and test. Build manifests and split original groups before exporting tiles:

```bash
python prepare_data.py manifest --images /data/images --masks /data/masks --image-glob "**/*.png" --mask-extension .png --output data/sonar/all.json
python prepare_data.py split --manifest data/sonar/all.json --output data/sonar --seed 42
```

For existing patches, add `--group-regex` whose first capture identifies the original scene. If the collection really has **3,150 independent source groups**, you may add `--counts 2150 535 465` to `split` (train/validation/test order). With related patches, prioritize group separation; exact image counts can differ. LabelMe conversion, explicit preprocessing, binary masks and color masks are documented in [DATASETS.md](docs/DATASETS.md).

## Train and resume

Edit data paths and class definitions first. The GPU profile starts with batch 2/workers 0; the paper-oriented profile uses batch 16/workers 4. Both use the same network widths and 256 crops. Memory use has not been measured.

```bash
python gpu.py train --dry-run
python gpu.py train
python run.py train --config configs/sonar_semantic.json --device cuda:0
python gpu.py train --precision fp16
python gpu.py train --resume artifacts/gpu/last.pt
```

The paper specifies Adam, 300 epochs, lr=1e-4 for the first 120 epochs followed by linear decay to 1e-5, Xavier kernel initialization and constant biases. This implementation uses zero biases and five stochastic views per training image per epoch. Augmentation ranges and boundary-loss constants are explicit configuration choices.

TSOM is initially inactive. After five warmup epochs, a confusion matrix is computed **only from the first 64 training-manifest images**. Exact minimum cuts split foreground labels recursively, with background separated at the root. The topology is then fixed. These calibration details resolve omissions in the article; they are configurable. `best.pt` is selected by validation MIoU **only after TSOM activates**; `last.pt` is saved every epoch. Tree-enabled runs require `epochs > tree_warmup_epochs`.

Checkpoints restore weights, tree topology/activation, optimizer, schedule, AMP scaler, epoch, best MIoU, Python/NumPy/PyTorch/CUDA RNG and DataLoader generator at epoch boundaries. Resume rejects changed architecture, split entries, precision and training settings. Exact bitwise repeatability across environments is not guaranteed. For binary foreground/background segmentation use [configs/sonar_binary.json](configs/sonar_binary.json); this changes the task from six-class segmentation.

## Evaluate and predict

```bash
python gpu.py validate
python gpu.py validate --manifest data/sonar/test.json --output artifacts/test_metrics.json
python gpu.py predict --image assets/real_imagery/aircraft.png
python run.py predict --checkpoint artifacts/gpu/best.pt --image /data/sonar.png --device cuda:0 --mode tile --size 256 --overlap 64 --output artifacts/prediction
```

Sliding-window inference preserves the original image dimensions, blends overlapping softmax probabilities with a clamped Hann window, and keeps full-image accumulators on CPU. Only one tile enters the GPU at a time. An explicitly different `--mode resize` is available. Predictions contain `labels.png`, `color.png`, `probabilities.npy`, an RGB `overlay.png` when applicable, and `metadata.json`.

Evaluation aggregates a dataset-wide confusion matrix and reports **PA, MPA, MIoU and FWIoU**, plus mean/per-class F1, per-class recall/IoU and 101 foreground PR thresholds. Background participates in semantic metrics; ignored pixels do not. Foreground PR collapses classes 1..5 into one foreground class. Class means exclude undefined terms; full counts and policies are saved. These reports contain computed target-machine results, never copied paper numbers.

## Layout and verification

```text
sonar_dmdc/      Network blocks, tree, loss, data, inference and metrics
configs/        Six-class, binary and LabelMe label profiles
docs/           Paper mapping and dataset setup
assets/         Five real sonar crops, embedded payload and attribution
tools/          Static checks, target-machine checks and viewer export
gpu.py          doctor / train / validate / predict
run.py          Native train / evaluate / predict
demo.py         Viewer server or target-machine real-image prediction
demo.html       Standalone real-imagery comparison viewer
```

Source/config/image checks and viewer syntax are checked without importing the model. Target-machine numerical checks are supplied in [tools/check_runtime.py](tools/check_runtime.py); their status and limits are recorded in [VALIDATION.md](VALIDATION.md). No local training, inference, forward/backward, CUDA probe, benchmark accuracy, timing or memory measurement is represented as passed.

Code: [MIT](LICENSE). Publication-derived imagery has separate IEEE rights identified in [THIRD_PARTY.md](THIRD_PARTY.md); it is excluded from the code license. Original dataset terms remain separate.
