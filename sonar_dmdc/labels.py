"""Explicit sonar class IDs, binary foreground values and color mask decoding."""
import numpy as np
import torch

CLASSES = ['background', 'aircraft', 'ship', 'car', 'human_body', 'mine']
PALETTE = [[0, 0, 0], [255, 90, 70], [70, 160, 245], [245, 195, 65], [175, 100, 220], [70, 210, 145]]


def decode_label(array, config):
    mode, classes = config.get('label_mode', 'indexed'), config['num_classes']
    ignore = config.get('ignore_index', 255)
    if mode == 'color':
        colors = config.get('label_colors')
        if array.ndim != 3 or array.shape[-1] < 3 or colors is None or len(colors) != classes:
            raise ValueError('Color masks require an explicit RGB color for each class')
        result = np.full(array.shape[:2], -1, dtype=np.int64)
        for i, color in enumerate(colors):
            result[(array[..., :3] == color).all(-1)] = i
        if (result < 0).any():
            raise ValueError('Unknown mask colors; convert explicitly instead of guessing')
    else:
        if array.ndim != 2 or not np.isfinite(array).all() or not np.equal(array, np.floor(array)).all():
            raise ValueError('Indexed/binary masks must be finite integer HW arrays')
        result = array.astype(np.int64)
        if mode == 'binary':
            if classes != 2:
                raise ValueError('Binary masks require two model classes: background and foreground')
            foreground = set(config.get('foreground_values', [1, 255]))
            background = set(config.get('background_values', [0]))
            ignored = set(config.get('ignore_values', [128]))
            if not foreground or not background or foreground & background or foreground & ignored or background & ignored:
                raise ValueError('Raw foreground, background and ignore values must be disjoint')
            if not np.isin(result, list(foreground | background | ignored)).all():
                raise ValueError('Unknown raw binary labels')
            result = np.where(np.isin(result, list(foreground)), 1,
                              np.where(np.isin(result, list(background)), 0, ignore))
        elif mode != 'indexed':
            raise ValueError('label_mode must be indexed, binary or color')
    valid = result != ignore
    if ((result[valid] < 0) | (result[valid] >= classes)).any():
        raise ValueError('Class IDs do not match num_classes')
    return torch.from_numpy(result.copy())
