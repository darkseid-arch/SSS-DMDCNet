"""Dynamic multiscale, receptive-field and feature fusion blocks."""
import torch
from torch import nn
from torch.nn import functional as F


class ConvNormAct(nn.Sequential):
    def __init__(self, source, target, kernel=3, dilation=1, groups=1):
        if isinstance(kernel, tuple):
            padding = tuple((k//2)*d for k, d in zip(kernel, dilation))
        else:
            padding = (kernel//2)*dilation
        super().__init__(nn.Conv2d(source, target, kernel, padding=padding, dilation=dilation,
                                   groups=groups, bias=False), nn.BatchNorm2d(target), nn.ReLU(inplace=False))


class DynamicScale(nn.Module):
    """Figure 3: atrous features modulated by input-dependent pooled context."""
    def __init__(self, channels, rate):
        super().__init__()
        self.rate = rate
        self.spatial = nn.Sequential(ConvNormAct(channels, channels, 3, rate),
                                      ConvNormAct(channels, channels, 1), nn.Conv2d(channels, channels, 1))
        self.context = nn.Sequential(nn.Conv2d(channels, channels, 1), nn.ReLU(inplace=False),
                                      nn.Conv2d(channels, channels, rate))
        self.fuse = ConvNormAct(channels, channels, 1)

    def forward(self, x):
        context = F.adaptive_avg_pool2d(x, (self.rate, self.rate))
        weights = self.context(context).sigmoid()
        return self.fuse(self.spatial(x)*weights)


class DMDCConv(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.branches = nn.ModuleList([DynamicScale(channels, r) for r in (1, 3, 5)])
        self.output = ConvNormAct(channels*3, channels, 1)

    def forward(self, x):
        return self.output(torch.cat([branch(x) for branch in self.branches], 1))


class ChannelAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(8, channels//2)
        self.squeeze = nn.Conv2d(channels*2, hidden, 1)
        self.excite = nn.Sequential(nn.Conv2d(hidden+channels*2, channels, 1), nn.ReLU(inplace=False),
                                     nn.Conv2d(channels, channels, 1))
        self.beta = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        average, maximum = x.mean((-2, -1), keepdim=True), x.amax((-2, -1), keepdim=True)
        pooled = torch.cat((average, maximum), 1)
        weight = self.excite(torch.cat((self.squeeze(pooled), pooled), 1)).float().softmax(1).to(x.dtype)
        # Explicitly disable autocast: channel dot products can overflow fp16.
        with torch.autocast(device_type=x.device.type, enabled=False):
            flat = x.float().flatten(2)
            # Equations 5-6: channel-channel attention, not spatial HW x HW.
            attention = (flat @ flat.transpose(1, 2)).softmax(1)
            mixed = (attention.transpose(1, 2) @ flat).reshape_as(x).to(x.dtype)
        return x+x*weight+self.beta*mixed


class AdaptiveReceptiveField(nn.Module):
    def __init__(self, channels):
        super().__init__()
        reduced = max(8, channels//6)
        self.reduce = ConvNormAct(channels, reduced, 1)
        self.horizontal = nn.ModuleList([ConvNormAct(reduced, reduced, (1, 3), (1, r)) for r in (2, 3, 4, 5)])
        self.vertical = nn.ModuleList([ConvNormAct(reduced, reduced, (3, 1), (r, 1)) for r in (2, 3, 4, 5)])
        self.pooled = ConvNormAct(reduced, reduced, 1)
        self.attention = ChannelAttention(reduced*6)
        self.restore = ConvNormAct(reduced*6, channels, 1)

    def forward(self, x):
        base = self.reduce(x)
        previous_h = previous_v = torch.zeros_like(base)
        branches = []
        for horizontal, vertical in zip(self.horizontal, self.vertical):
            h = horizontal(base+previous_h)
            v = vertical(h+previous_v)
            branches.append(v)
            previous_h, previous_v = h, v
        branches.extend((self.pooled(F.avg_pool2d(base, 3, stride=1, padding=1)), base))
        return self.restore(self.attention(torch.cat(branches, 1)))


class FeatureFusionAttention(nn.Module):
    def __init__(self, channels, edge_kernel=7):
        super().__init__()
        hidden = max(8, channels//2)
        k = edge_kernel
        self.horizontal = nn.Sequential(nn.Conv2d(channels, hidden, (1, k), padding=(0, k//2)),
                                          nn.Conv2d(hidden, 1, (k, 1), padding=(k//2, 0)))
        self.vertical = nn.Sequential(nn.Conv2d(channels, hidden, (k, 1), padding=(k//2, 0)),
                                        nn.Conv2d(hidden, 1, (1, k), padding=(0, k//2)))
        self.low_extract, self.high_extract = ConvNormAct(channels, hidden), ConvNormAct(channels, hidden)
        self.low_restore, self.high_restore = ConvNormAct(hidden, channels, 1), ConvNormAct(hidden, channels, 1)
        self.output = ConvNormAct(channels*2, channels, 1)

    def forward(self, low, high):
        if low.shape[-2:] != high.shape[-2:]:
            high = F.interpolate(high, size=low.shape[-2:], mode='bilinear', align_corners=False)
        edge = self.horizontal(low)+self.vertical(low)
        salient = low*(edge+low.amax(1, keepdim=True)).sigmoid()
        product = self.low_extract(salient)*self.high_extract(high)
        low_refined = salient+self.low_restore(product)
        high_refined = high+self.high_restore(product)
        return self.output(torch.cat((low_refined, high_refined), 1))
