# Data and annotation conventions

## Article collection

Section IV-A describes 3,150 collected side-scan sonar images, mostly from public photo-sharing sites with some from existing sonar databases. The five foreground categories are aircraft, ship, car, human body and mine. Images are stored/cropped to 512 x 512, median filtering and linear interpolation are mentioned, and LabelMe supplies pixel annotations. Section IV-C uses 2,150 training, 535 validation and 465 test images; augmentation expands training to 10,750 views and training crops are 256 x 256.

The supplied PDF did not include the full collection, exact memberships or original annotation files. This package provides no invented download endpoint. Acquire authorized source data and preserve its license. The five Figure 9 crops are visual examples only and cannot supply these experimental splits or segmentation labels.

## Labels and manifests

| Internal ID | Meaning | Default display RGB |
|---|---|---|
| 0 | background | 0,0,0 |
| 1 | aircraft | 255,90,70 |
| 2 | ship | 70,160,245 |
| 3 | car | 245,195,65 |
| 4 | human body | 175,100,220 |
| 5 | mine | 70,210,145 |
| 255 | ignored / unannotated | omitted from loss and metrics |

The display palette is an implementation choice. It does not decode raw color annotations automatically. `label_mode=indexed` accepts integer HW masks. Palette-index PNGs retain numeric indices; an embedded visualization palette does not remap them. `label_mode=color` requires an exact `data.label_colors` list in class order; unknown colors fail. No RGB void color is inferred. JPEG and antialiased label maps should be converted explicitly to exact class values.

`configs/sonar_binary.json` handles raw binary 0 background, 1 or **255 foreground**, and 128 ignore, producing internal 0/1/255. Here raw 255 is a foreground value, not an ignore value. For red-on-black RGB binary annotations use `label_mode=color`, two classes and `label_colors=[[0,0,0],[255,0,0]]`. Collapsing the task to binary changes its semantics and is not six-class evaluation.

Each manifest row has `image`, `mask`, `group`. Paths may be absolute or relative to that manifest. Input supports PNG/JPEG, HWC TIFF and HWC NPY; labels support integer/color masks. Grayscale inputs are repeated into three channels; selected channels and `image_scale` are explicit. CHW storage, complex values and inputs outside [0,1] after scaling are rejected. Convert those formats first.

## LabelMe conversion

```bash
python data_tools.py labelme --input /data/labelme --mapping configs/labelme_labels.json --output /data/index_masks
```

The mapping must exactly match your annotation names. Polygon, rectangle and circle shapes are supported; unknown labels/shapes fail. Background starts at 0, later shapes overwrite earlier ones, and outputs are new grayscale integer PNGs with the same relative stems. This conversion assumes that unlabeled areas really are background; use explicit ignore annotations/conversion for partially annotated images. Line/point annotations cannot define a segmentation region automatically. Pair masks with the corresponding image, not the JSON thumbnail.

## Explicit preprocessing

```bash
python data_tools.py preprocess --image /data/image.png --mask /data/mask.png --size 512 --median 3 --output /data/processed_scene01
```

The helper applies a 3 x 3 median filter to an 8-bit L/RGB input, bilinear image resizing, and nearest-neighbor mask resizing. It writes new files and a preprocessing record. The exact median kernel and interpolation operation are completion choices; the paper does not specify their full parameters. This is a resize helper, not a reconstruction of the paper's crop membership or radiometric calibration. Do not median-filter class masks or resize them bilinearly. Retain original source files and group IDs.

## Group splitting and tiling

```bash
python prepare_data.py manifest --images /data/images --masks /data/masks --image-glob "**/*.png" --mask-extension .png --output data/sonar/all.json
python prepare_data.py split --manifest data/sonar/all.json --output data/sonar --seed 42
python prepare_data.py tile --manifest data/sonar/train.json --size 512 --stride 512 --output data/tiles/train
```

Only use the generated tile manifest for its own split. Split before tiling; otherwise neighboring patches from the same original scene can leak into evaluation. `--group-regex "^([^/]+)_tile"` is one possible convention for names such as `scene01_tile00.png`; adapt it to your filenames. The first capture must identify the original scene, not a target class or an individual patch.

Default validation/test fractions are 535/3150 and 465/3150 **of source groups**. Exact `--counts 2150 535 465` applies only to 3,150 independent groups and is not a claim that the original split was recovered. Duplicate images/masks and shared scene groups are rejected. Near-duplicate images under different filenames require a separate dataset audit.

Training uses five independently sampled views per entry per epoch, flips, quarter rotations, scale 0.8..1.2 and random 256 crops; it does not store a purported exact 10,750-image historical augmentation archive. Validation/test use complete original dimensions and no augmentation. TSOM calibration uses training labels only.

`prepare_data.py synthetic` optionally generates clearly artificial six-class pipeline exercises. They are not part of the default demo, not real sonar, and not suitable for reported paper results. The generator and all training/inference commands were left unrun during preparation.
