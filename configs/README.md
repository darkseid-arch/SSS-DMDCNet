# Configuration profiles

| File | Task | Training batch/workers | Path base |
|---|---|---|---|
| `../gpu_config.json` | Six-class sonar | 2 / 0 | repository root |
| `sonar_semantic.json` | Six-class paper-oriented profile | 16 / 4 | this directory |
| `sonar_binary.json` | Background/foreground ablation | 16 / 4 | this directory |
| `labelme_labels.json` | LabelMe name-to-index mapping | not a training profile | exact annotation names |

Training profiles share default model widths and crop 256. The paper profile preserves stated optimizer/schedule/batch settings; additional options are documented completion choices. None is a tested memory or reproduction guarantee.

Keep model/data class counts, class names, palette and raw mask convention aligned. `model.use_dmdc/use_arfm/use_ffam/use_tree` provide explicit ablations. Disabled blocks remain registered so all architectures have predictable checkpoint keys; their unused parameters receive no gradients. `use_tree=false` removes warmup eligibility restrictions. Changing a flag changes the forward computation and requires a new run.

The tree's width must be divisible by its group count; the default is 64/32. Use input widths >=32 and five encoder widths >=8. Very small training batches/coarse maps may require a deliberate BN policy. `freeze_bn=true` freezes running-statistic updates (affine parameters remain trainable), not a pretrained normalization state.

Adjust all dataset paths before training. The manifests, data arrays and model weights are user-provided or generated on the target machine and are not bundled.
