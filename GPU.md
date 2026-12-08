# GPU training and validation

All commands here are for the machine on which you intend to train. They were **not run during source preparation**.

## Environment

Use Python 3.11, an NVIDIA GPU and an appropriate NVIDIA driver. Install a CUDA-enabled PyTorch wheel using the [official platform selector](https://pytorch.org/get-started/locally/), then `python -m pip install -r requirements-gpu.txt`. The requirements range starts at PyTorch 2.4 because the code uses `torch.amp.GradScaler` and restricted checkpoint loading. A supported wheel/driver combination matters more than the presence of a standalone CUDA toolkit; this repository has no compiled custom operators.

```bash
python gpu.py doctor
python gpu.py doctor --probe
python tools/check_runtime.py --device cuda:0
```

`doctor` reports the selected visible GPU and PyTorch CUDA runtime. `--probe` explicitly runs a small CUDA forward/backward diagnostic. `check_runtime.py` executes network and numerical checks, not paper experiments. Neither was executed by the preparer.

## Configure and train

Update `gpu_config.json`: `data.train/val/test`, raw label interpretation, class names, class count, channels and input scale. Relative paths resolve from the configuration file. Manifests are checked for common images, masks and source groups across all splits. The six-class default expects raw IDs 0..5 and ignore 255. Grayscale inputs are repeated into three channels; a one-channel model requires `model.in_channels=1` and `data.channels=[0]` together.

```bash
python gpu.py train --dry-run
python gpu.py train --device cuda:0
python gpu.py train --device cuda:0 --precision fp16
python gpu.py train --device cuda:0 --precision bf16
python gpu.py train --resume artifacts/gpu/last.pt
```

`--dry-run` only prints the native command and does not import PyTorch, read a dataset or inspect GPUs. The default is FP32. FP16 uses a gradient scaler; BF16 requires device support. Channel-affinity matrix multiplication and loss reductions are forced to FP32. Mixed precision may still need validation on your target hardware. An explicit CUDA request fails on unavailable CUDA; there is no silent CPU fallback.

The starting profile uses batch 2/workers 0/crop 256; the paper-oriented configuration uses batch 16. These are unmeasured starting points. On memory exhaustion reduce batch size first, then crop/tile size; changing widths changes the architecture. Batch normalization at very small feature maps may need batch size >=2 or an explicitly documented `model.freeze_bn=true` choice. The tree operates at full output resolution and adds memory use. No GPU-memory estimate is claimed.

Changing the total epochs also changes the decay schedule. Short exercises must lower `tree_warmup_epochs` below their epoch count. `best.pt` is unavailable during the warmup; use a completed tree-active run for the default prediction command. Reuse an existing run with `--resume`, or choose a new `--output` directory. Resume at an epoch boundary; no mid-batch recovery or distributed training is implemented.

## Held-out metrics and prediction

```bash
python gpu.py validate --checkpoint artifacts/gpu/best.pt --manifest data/sonar/test.json --output artifacts/gpu/test.json
python gpu.py predict --checkpoint artifacts/gpu/best.pt --image /data/sonar.png --output artifacts/prediction
```

`validate` maps to `run.py evaluate`; `--size 256 --overlap 64 --mode tile` are native defaults. Training-validation settings come from `validation` in the config. Keep the same mode/size/overlap when comparing runs. Training entries saved in the checkpoint are used to reject evaluation leakage even when the original training manifest no longer exists.

`labels.png` stores internal IDs; `probabilities.npy` is float32 C,H,W. `color.png` is display-only and can be loaded into the viewer. Complex sonar samples must first be converted to an explicit intensity/display product. Integer/float image values must match `image_scale` and fall in [0,1] after division; no hidden percentile normalization is applied.
