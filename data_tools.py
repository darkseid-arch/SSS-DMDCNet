"""Optional non-destructive image preprocessing and LabelMe rasterization.

Run on the target machine. This module does not import the model or PyTorch.
"""
import argparse
import json
import math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter


def fresh(destination):
    path = Path(destination).resolve()
    if path.exists():
        raise FileExistsError(f'Output must be new: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def rasterize(annotation, mapping, destination):
    record = json.loads(Path(annotation).read_text(encoding='utf-8'))
    width, height = int(record['imageWidth']), int(record['imageHeight'])
    if min(width, height) < 1 or not mapping or any(not 0 <= v <= 254 for v in mapping.values()):
        raise ValueError('Positive image dimensions and label IDs 0..254 required')
    canvas = Image.new('L', (width, height), 0)
    draw = ImageDraw.Draw(canvas)
    for shape in record['shapes']:
        label, points = shape['label'], [tuple(map(float, p)) for p in shape['points']]
        if label not in mapping:
            raise ValueError(f'Unmapped LabelMe label: {label}')
        if not all(len(p) == 2 and all(math.isfinite(v) for v in p) for p in points):
            raise ValueError('Shape coordinates must be finite x,y pairs')
        kind, value = shape.get('shape_type', 'polygon'), mapping[label]
        if kind == 'polygon' and len(points) >= 3:
            draw.polygon(points, fill=value)
        elif kind == 'rectangle' and len(points) == 2:
            x, y = zip(*points)
            draw.rectangle((min(x), min(y), max(x), max(y)), fill=value)
        elif kind == 'circle' and len(points) == 2:
            (x, y), (u, v) = points
            radius = math.hypot(u-x, v-y)
            draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=value)
        else:
            raise ValueError(f'Unsupported LabelMe shape: {kind}')
    canvas.save(fresh(destination))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    lm = sub.add_parser('labelme')
    lm.add_argument('--input', required=True, help='Directory containing LabelMe JSON files')
    lm.add_argument('--mapping', required=True, help='JSON label-name to integer-ID map')
    lm.add_argument('--output', required=True)
    pp = sub.add_parser('preprocess')
    pp.add_argument('--image', required=True)
    pp.add_argument('--mask', required=True)
    pp.add_argument('--output', required=True)
    pp.add_argument('--size', type=int, default=512)
    pp.add_argument('--median', type=int, default=3)
    args = parser.parse_args()
    if args.command == 'labelme':
        mapping = json.loads(Path(args.mapping).read_text(encoding='utf-8'))
        sources = sorted(Path(args.input).rglob('*.json'))
        if not sources:
            raise ValueError('No annotation files found')
        for source in sources:
            relative = source.relative_to(args.input).with_suffix('.png')
            rasterize(source, mapping, Path(args.output)/relative)
    else:
        if args.size < 32 or args.median < 1 or args.median % 2 != 1:
            raise ValueError('Require size>=32 and positive odd median kernel')
        image, mask = Image.open(args.image), Image.open(args.mask)
        if image.size != mask.size:
            raise ValueError('Image/mask dimensions differ')
        # Explicit 8-bit visual-image operation; preserve raw arrays separately.
        if image.mode not in ('L', 'RGB') or mask.mode not in ('L', 'P', 'RGB', 'I;16', 'I'):
            raise ValueError('Preprocessing supports 8-bit L/RGB inputs and integer/color masks')
        original = image.size
        image = image.filter(ImageFilter.MedianFilter(args.median)).resize((args.size, args.size), Image.Resampling.BILINEAR)
        if mask.mode == 'P':
            mask = Image.frombytes('L', mask.size, mask.tobytes())
        mask = mask.resize((args.size, args.size), Image.Resampling.NEAREST)
        root = Path(args.output)
        image.save(fresh(root/'image.png'))
        mask.save(fresh(root/'mask.png'))
        fresh(root/'preprocessing.json').write_text(json.dumps({
            'image': str(Path(args.image).resolve()), 'mask': str(Path(args.mask).resolve()),
            'original_size': original, 'size': args.size, 'median_kernel': args.median,
            'image_resampling': 'bilinear', 'mask_resampling': 'nearest',
            'note': 'Explicit completion choice; do not mix source groups across splits.'}, indent=2), encoding='utf-8')
    print(f'Written: {Path(args.output).resolve()}')


if __name__ == '__main__':
    main()
