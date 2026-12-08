"""Single-GPU training, complete checkpoints and held-out full-image metrics."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from gpu_runtime import Precision, require_device, floats
from .data import SegmentationDataset, load_manifest, assert_disjoint, read_image, read_label
from .model import SonarDMDCNet
from .losses import boundary_loss
from .metrics import SegmentationMetrics, ForegroundPR
from .inference import predict


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def load_config(path):
    path = Path(path).resolve()
    cfg = json.loads(path.read_text(encoding='utf-8'))
    for key in ('train', 'val', 'test'):
        if cfg['data'].get(key):
            cfg['data'][key] = str((path.parent/cfg['data'][key]).resolve())
    for key in ('output',):
        if cfg.get('training', {}).get(key):
            cfg['training'][key] = str((path.parent/cfg['training'][key]).resolve())
    if cfg['model']['num_classes'] != cfg['data']['num_classes']:
        raise ValueError('Model/data class counts differ')
    if len(cfg['data'].get('channels', [0, 1, 2])) != cfg['model'].get('in_channels', 3):
        raise ValueError('Selected image channels must match model.in_channels')
    return cfg


def atomic_checkpoint(state, destination):
    destination = Path(destination)
    temporary = destination.with_suffix('.tmp')
    torch.save(state, temporary)
    os.replace(temporary, destination)


def read_checkpoint(path):
    # Checkpoints produced by this repository contain primitive containers/tensors.
    return torch.load(path, map_location='cpu', weights_only=True)


def make_model(checkpoint, device):
    cfg = dict(checkpoint['model_config'])
    model = SonarDMDCNet(cfg).to(device)
    model.load_state_dict(checkpoint['model'], strict=True)
    return model


def evaluate(model, manifest, data, precision, size=512, mode='tile', overlap=128):
    model.eval()
    meter = SegmentationMetrics(data['num_classes'], data.get('ignore_index', 255))
    curve = ForegroundPR(data.get('ignore_index', 255))
    for row in load_manifest(manifest):
        image = read_image(row['image'], data.get('channels', [0, 1, 2]), data.get('image_scale', 255))
        target = read_label(row['mask'], data)
        if image.shape[-2:] != target.shape:
            raise ValueError(f'Image/mask shape mismatch: {row["image"]}')
        prob = predict(model, image, precision, size, mode, overlap)
        meter.update(prob.argmax(0).numpy(), target.numpy())
        curve.update(prob[1:].sum(0).numpy(), target.numpy())
    result = meter.results()
    result['foreground_pr'] = curve.results()
    result.update({'manifest': str(manifest), 'inference_mode': mode, 'tile_or_resize_size': size,
                   'overlap': overlap, 'class_names': data.get('class_names')})
    return result


def calibrate_tree(model, training_rows, data, precision, options, output):
    count = options.get('tree_calibration_images', 64)
    if count < 1:
        raise ValueError('tree_calibration_images must be positive')
    meter = SegmentationMetrics(data['num_classes'], data.get('ignore_index', 255))
    model.eval()
    selected = training_rows[:count]
    for row in selected:
        image = read_image(row['image'], data.get('channels', [0, 1, 2]), data.get('image_scale', 255))
        target = read_label(row['mask'], data)
        prob = predict(model, image, precision, data.get('crop_size', 256), 'resize', 0)
        meter.update(prob.argmax(0).numpy(), target.numpy())
    if meter.confusion.sum() == 0:
        raise ValueError('Training calibration contains no valid labels')
    topology = model.tree.configure(meter.confusion.tolist())
    report = {'source': 'Training split only; no validation/test labels', 'images': [r['image'] for r in selected],
              'confusion': meter.confusion.tolist(), 'topology': topology,
              'background_class': 0, 'policy': 'Fixed background root; exact minimum cuts among foreground classes'}
    (output/'tree_calibration.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


def train(config_path, device_name='cuda:0', resume=None, precision_override=None,
          epochs=None, batch_size=None, output_override=None):
    cfg = load_config(config_path)
    data, options = cfg['data'], cfg['training']
    if epochs is not None:
        options['epochs'] = epochs
    if batch_size is not None:
        options['batch_size'] = batch_size
    if precision_override:
        options['precision'] = precision_override
    if min(options['batch_size'], options['epochs']) < 1 or options.get('workers', 0) < 0:
        raise ValueError('Positive batch/epoch counts and nonnegative workers are required')
    if cfg['model'].get('use_tree', True) and not 0 <= options.get('tree_warmup_epochs', 5) < options['epochs']:
        raise ValueError('Tree-enabled training needs 0<=tree_warmup_epochs<epochs')
    if not 0 < options.get('min_lr', 1e-5) <= options.get('lr', 1e-4) or options.get('hold_epochs', 120) < 0:
        raise ValueError('Require 0<min_lr<=lr and nonnegative hold_epochs')
    splits = [load_manifest(data['train']), load_manifest(data['val'])]
    if data.get('test'):
        splits.append(load_manifest(data['test']))
    assert_disjoint(*splits)
    output = Path(output_override or options['output']).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if not resume and (output/'last.pt').exists():
        raise FileExistsError('Existing training run: use --resume or a new output directory')
    options['output'] = str(output)
    device = require_device(device_name)
    seed = int(options.get('seed', 42))
    seed_everything(seed)
    precision = Precision(device, options.get('precision', 'fp32'))
    model = SonarDMDCNet(cfg['model']).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=options.get('lr', 1e-4), weight_decay=options.get('weight_decay', 0.))
    hold = options.get('hold_epochs', 120)
    ratio = options.get('min_lr', 1e-5)/options.get('lr', 1e-4)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: 1. if epoch < hold else 1.-min(1., (epoch-hold+1)/max(1, options['epochs']-hold))*(1.-ratio))
    generator = torch.Generator().manual_seed(seed)
    start, best = 0, -1.
    if resume:
        saved = read_checkpoint(resume)
        expected_model = asdict(model.config)
        old_model = dict(saved['model_config'])
        # JSON list/tuple differences are cosmetic.
        if json.dumps(expected_model, sort_keys=True) != json.dumps(old_model, sort_keys=True):
            raise ValueError('Resume architecture differs from checkpoint')
        if saved['config']['training']['epochs'] != options['epochs']:
            raise ValueError('Resume requires the original epoch schedule; do not override --epochs')
        if saved.get('split_entries') != splits:
            raise ValueError('Resume requires the original manifest entries and source-scene splits')
        for key in ('num_classes', 'label_mode', 'channels', 'image_scale', 'class_names', 'ignore_index',
                    'crop_size', 'patches_per_scene', 'color_jitter', 'rotate90', 'scale_range', 'foreground_values', 'background_values', 'ignore_values', 'label_colors'):
            if saved['config']['data'].get(key) != data.get(key):
                raise ValueError(f'Resume data setting changed: {key}')
        for key in ('batch_size', 'workers', 'seed', 'lr', 'weight_decay',
                    'alpha', 'boundary_gamma', 'boundary_window', 'ssim_window', 'hold_epochs', 'min_lr', 'clip_grad', 'tree_warmup_epochs', 'tree_calibration_images'):
            if saved['config']['training'].get(key) != options.get(key):
                raise ValueError(f'Resume training setting changed: {key}')
        if saved.get('precision', 'fp32') != precision.mode:
            raise ValueError('Resume requires the saved precision mode')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        precision.restore(saved)
        start, best = saved['epoch']+1, saved['best_miou']
        random.setstate(saved['rng']['python'])
        ns = saved['rng']['numpy']
        np.random.set_state((ns[0], np.asarray(ns[1], dtype=np.uint32), ns[2], ns[3], ns[4]))
        torch.set_rng_state(saved['rng']['torch'])
        generator.set_state(saved['rng']['loader'])
        if device.type == 'cuda' and saved['rng']['cuda']:
            if len(saved['rng']['cuda']) != torch.cuda.device_count():
                raise ValueError('Exact resume requires the same visible CUDA device count')
            torch.cuda.set_rng_state_all(saved['rng']['cuda'])
    dataset = SegmentationDataset(data['train'], data, training=True)
    loader = DataLoader(dataset, batch_size=options['batch_size'], shuffle=True,
                        num_workers=options.get('workers', 0), pin_memory=device.type == 'cuda',
                        worker_init_fn=seed_worker, generator=generator, persistent_workers=False)
    (output/'config.json').write_text(json.dumps(cfg, indent=2), encoding='utf-8')
    val = cfg.get('validation', {})
    for epoch in range(start, options['epochs']):
        if model.config.use_tree and not bool(model.tree.ready) and epoch >= options.get('tree_warmup_epochs', 5):
            calibrate_tree(model, splits[0], data, precision, options, output)
        model.train()
        beginning, total, samples = time.monotonic(), 0., 0
        component_totals = {'wbce': 0., 'ssim': 0.}
        for image, target, _ in loader:
            image, target = image.to(device, non_blocking=True), target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with precision.autocast():
                prediction = model(image)
            loss, components = boundary_loss(floats(prediction), target,
                options.get('alpha', .5), options.get('boundary_gamma', 5.), options.get('boundary_window', 31), options.get('ssim_window', 11), data.get('ignore_index', 255))
            precision.backward_step(loss, optimizer, model.parameters(), options.get('clip_grad', 1.))
            total += float(loss.detach())*len(image)
            for name, value in components.items():
                component_totals[name] += value * len(image)
            samples += len(image)
        result = evaluate(model, data['val'], data, precision, val.get('size', 512),
                          val.get('mode', 'tile'), val.get('overlap', 128))
        if result['miou'] is None:
            raise ValueError('Validation set has no valid pixels')
        selection_ready = not model.config.use_tree or bool(model.tree.ready)
        improved = selection_ready and result['miou'] > best
        if selection_ready:
            best = max(best, result['miou'])
        used_lr = optimizer.param_groups[0]['lr']
        scheduler.step()
        ns = np.random.get_state()
        state = {'model': model.state_dict(), 'model_config': asdict(model.config), 'config': cfg,
                 'split_entries': splits,
                 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                 'epoch': epoch, 'best_miou': best, **precision.state(),
                 'rng': {'python': random.getstate(), 'numpy': (ns[0], ns[1].tolist(), ns[2], ns[3], ns[4]),
                         'torch': torch.get_rng_state(), 'loader': generator.get_state(),
                         'cuda': torch.cuda.get_rng_state_all() if device.type == 'cuda' else []}}
        atomic_checkpoint(state, output/'last.pt')
        if improved:
            atomic_checkpoint(state, output/'best.pt')
        record = {'epoch': epoch+1, 'train_loss': total/max(1, samples), 'lr': used_lr,
                  'loss_components': {name: value/max(1, samples) for name, value in component_totals.items()},
                  'seconds': time.monotonic()-beginning, 'tree_active': bool(model.tree.ready), **result}
        with (output/'history.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record)+'\n')
        print(json.dumps(record), flush=True)
    return output
