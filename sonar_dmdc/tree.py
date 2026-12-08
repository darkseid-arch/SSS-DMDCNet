"""Training-confusion-guided foreground minimum cuts and residual tree heads."""
import itertools
import torch
from torch import nn
from torch.nn import functional as F


def minimum_partition(classes, confusion):
    """Exact deterministic weighted cut for small foreground label sets.

    The first class is fixed on the left to avoid symmetric duplicates.
    All tied cuts choose the lexicographically earliest partition.
    """
    classes = sorted(classes)
    if not 2 <= len(classes) <= 12:
        raise ValueError('Exact minimum cut supports 2..12 classes per partition')
    best = None
    for size in range(1, len(classes)):
        for rest in itertools.combinations(classes[1:], size-1):
            left = [classes[0], *rest]
            right = [i for i in classes if i not in left]
            cost = sum(float(confusion[i][j])+float(confusion[j][i]) for i in left for j in right)
            candidate = (cost, tuple(left), tuple(right))
            if best is None or candidate < best:
                best = candidate
    return list(best[1]), list(best[2])


def make_topology(classes, confusion=None):
    if not 2 <= classes <= 13:
        raise ValueError('Use background plus 1..12 foreground classes')
    nodes = []
    def build(labels, parent, fixed_background=False):
        if len(labels) == 1:
            return
        if fixed_background:
            left, right = [0], labels[1:]
        elif confusion is not None:
            left, right = minimum_partition(labels, confusion)
        else:
            middle = max(1, len(labels)//2)
            left, right = labels[:middle], labels[middle:]
        index = len(nodes)
        nodes.append({'left': left, 'right': right, 'parent': parent})
        build(left, index)
        build(right, index)
    build(list(range(classes)), -1, True)
    return nodes


class ResidualTransform(nn.Module):
    def __init__(self, channels, groups=32):
        super().__init__()
        if channels % groups:
            raise ValueError('Tree width must be divisible by transform groups')
        self.reduce = nn.Conv2d(channels, channels, 1, bias=False)
        self.group = nn.Conv2d(channels, channels, 3, padding=1, groups=groups, bias=False)
        self.restore = nn.Conv2d(channels, channels, 1, bias=False)
        self.norm1, self.norm2, self.norm3 = [nn.BatchNorm2d(channels) for _ in range(3)]

    def forward(self, x):
        y = F.relu(self.norm1(self.reduce(x)))
        y = F.relu(self.norm2(self.group(y)))
        return F.relu(x+self.norm3(self.restore(y)))


class TreeOptimization(nn.Module):
    def __init__(self, classes=6, channels=64, groups=32):
        super().__init__()
        self.classes = classes
        self.input = nn.Conv2d(classes, channels, 1)
        self.nodes = nn.ModuleList([ResidualTransform(channels, groups) for _ in range(classes-1)])
        self.heads = nn.ModuleList([nn.Conv2d(channels, 2, 1) for _ in range(classes-1)])
        self.register_buffer('membership', torch.full((classes-1, classes), -1, dtype=torch.long))
        self.register_buffer('parents', torch.full((classes-1,), -1, dtype=torch.long))
        self.register_buffer('ready', torch.tensor(False))
        self.configure(None, activate=False)

    @torch.no_grad()
    def configure(self, confusion, activate=True):
        if confusion is not None:
            if len(confusion) != self.classes or any(len(row) != self.classes for row in confusion):
                raise ValueError('Confusion matrix dimensions must include background and all foreground classes')
            if any(float(value) < 0 for row in confusion for value in row):
                raise ValueError('Confusion counts must be nonnegative')
        topology = make_topology(self.classes, confusion)
        self.membership.fill_(-1)
        for i, node in enumerate(topology):
            self.membership[i, node['left']] = 0
            self.membership[i, node['right']] = 1
            self.parents[i] = node['parent']
        self.ready.fill_(activate)
        return topology

    def forward(self, logits):
        if not bool(self.ready):
            return logits
        root = self.input(logits.softmax(1))
        features, choices = [], []
        for i, node in enumerate(self.nodes):
            parent = int(self.parents[i])
            x = root if parent < 0 else features[parent]+root
            feature = node(x)
            features.append(feature)
            choices.append(self.heads[i](feature).float().log_softmax(1))
        probabilities = torch.stack(choices, 1)  # B,N,2,H,W
        membership = self.membership[None, :, :, None, None]
        index = membership.clamp_min(0).expand(logits.shape[0], -1, -1, logits.shape[-2], logits.shape[-1])
        paths = probabilities.gather(2, index)
        paths = (paths*(membership >= 0)).sum(1)
        # A residual class score keeps the decoder's segmentation evidence.
        return logits.float()+paths
