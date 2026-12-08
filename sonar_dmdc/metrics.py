"""Dataset-level confusion matrix; absent-class handling is explicit."""
import numpy as np


class SegmentationMetrics:
    def __init__(self, classes, ignore_index=255):
        self.classes, self.ignore_index = classes, ignore_index
        self.confusion = np.zeros((classes, classes), dtype=np.int64)

    def update(self, prediction, target):
        p, y = np.asarray(prediction), np.asarray(target)
        if p.shape != y.shape:
            raise ValueError('Prediction and target shapes differ')
        valid = y != self.ignore_index
        p, y = p[valid], y[valid]
        if ((y < 0) | (y >= self.classes) | (p < 0) | (p >= self.classes)).any():
            raise ValueError('Invalid class index')
        self.confusion += np.bincount((y * self.classes + p).astype(np.int64), minlength=self.classes**2).reshape(self.classes, self.classes)

    def results(self):
        cm = self.confusion.astype(np.float64)
        tp = np.diag(cm)
        union = cm.sum(0) + cm.sum(1) - tp
        denominator = cm.sum(0) + cm.sum(1)
        iou = np.divide(tp, union, out=np.full_like(tp, np.nan), where=union > 0)
        f1 = np.divide(2 * tp, denominator, out=np.full_like(tp, np.nan), where=denominator > 0)
        recall = np.divide(tp, cm.sum(1), out=np.full_like(tp, np.nan), where=cm.sum(1) > 0)
        frequency = cm.sum(1)/max(1., cm.sum())
        values = lambda a: [None if np.isnan(v) else float(v) for v in a]
        return {'pa': float(tp.sum()/cm.sum()) if cm.sum() else None,
                'mpa': float(np.nanmean(recall)) if np.isfinite(recall).any() else None,
                'fwiou': float((frequency*np.nan_to_num(iou)).sum()) if cm.sum() else None,
                'per_class_recall': values(recall), 'oa': float(tp.sum() / cm.sum()) if cm.sum() else None,
                'miou': float(np.nanmean(iou)) if np.isfinite(iou).any() else None,
                'mf1': float(np.nanmean(f1)) if np.isfinite(f1).any() else None,
                'per_class_iou': values(iou), 'per_class_f1': values(f1),
                'valid_pixels': int(cm.sum()), 'confusion': self.confusion.tolist(),
                'absent_class_policy': 'Exclude classes with zero prediction and zero target support from macro means.'}


class ForegroundPR:
    """Exact counts for 101 fixed foreground-probability thresholds."""
    def __init__(self, ignore_index=255):
        self.ignore_index = ignore_index
        self.thresholds = np.linspace(0., 1., 101)
        self.edges = np.concatenate((self.thresholds, [np.nextafter(1., np.inf)]))
        self.positive = np.zeros(101, dtype=np.int64)
        self.negative = np.zeros(101, dtype=np.int64)

    def update(self, foreground_probability, target):
        valid = target != self.ignore_index
        probability = np.asarray(foreground_probability, dtype=np.float64)[valid].clip(0, 1)
        foreground = np.asarray(target)[valid] > 0
        self.positive += np.histogram(probability[foreground], self.edges)[0]
        self.negative += np.histogram(probability[~foreground], self.edges)[0]

    def results(self):
        tp = self.positive[::-1].cumsum()[::-1]
        fp = self.negative[::-1].cumsum()[::-1]
        support = int(self.positive.sum())
        precision = [float(a/(a+b)) if a+b else None for a, b in zip(tp, fp)]
        recall = [float(a/support) if support else None for a in tp]
        return {'definition': 'All classes except background=0 collapsed to foreground; probability=sum(foreground classes).',
                'thresholds': self.thresholds.tolist(), 'precision': precision, 'recall': recall,
                'foreground_pixels': support, 'background_pixels': int(self.negative.sum())}
