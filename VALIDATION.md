# Validation status

Source preparation respected the owner's instruction **not to run models on this computer**. No project model module was imported, no training DataLoader was iterated, and no neural forward/backward, training, prediction or CUDA probe was run. No benchmark scores, GPU memory or timing are available.

## Static checks

`python tools/check_source.py` uses standard-library AST/JSON/HTML/base64/hash checks only. It parses Python sources, resolves repository imports, checks training configuration keys and invariants, validates local documentation links, and verifies the five embedded real-image payloads against their PNG hashes/provenance. It checks that the default viewer contains no populated predictions. `SOURCE_CHECKS.json` records the delivered static check result.

The viewer JavaScript is extracted and syntax-checked with `node --check`. A local browser review checks imagery display, switching/reset, empty result state and layout. These are viewer checks, not segmentation inference. The release report states the observed review status.

## Target-machine numerical checks: supplied, not executed

```bash
python gpu.py doctor --probe
python tools/check_runtime.py --device cuda:0
```

The runtime script checks a known minimum-cut partition, fixed background root, parent order, normalized class-tree paths, tree checkpoint buffers, odd-size network output, finite loss and gradients through the core modules, ignored-pixel loss invariance, all-ignored differentiable zero, binary raw-255 foreground decoding, hand-computable PA/MPA/MIoU/FWIoU/PR, source-group leakage rejection and original-size probability tiling. Compact widths are used for these checks. A passing check does not reproduce the article's experimental tables or prove task accuracy.

Before a research run, inspect actual labels and source groups, execute numerical checks, train on authorized data, and report exact settings with held-out results. A complete interrupted/resumed training equivalence experiment and full-configuration memory/accuracy tests are left for the target machine.
