"""Five encoder/decoder stages with DMDC, ARFM, FFAM and TSOM."""
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from .blocks import ConvNormAct, DMDCConv, AdaptiveReceptiveField, FeatureFusionAttention
from .tree import TreeOptimization


@dataclass
class ModelConfig:
    in_channels: int = 3
    num_classes: int = 6
    widths: tuple = (32, 64, 128, 256, 512)
    tree_channels: int = 64
    tree_groups: int = 32
    edge_kernel: int = 7
    freeze_bn: bool = False
    use_dmdc: bool = True
    use_arfm: bool = True
    use_ffam: bool = True
    use_tree: bool = True


class EncoderStage(nn.Module):
    def __init__(self, source, target, kernels):
        super().__init__()
        self.convs = nn.Sequential(ConvNormAct(source, target, kernels[0]), ConvNormAct(target, target, kernels[1]))

    def forward(self, x):
        return F.max_pool2d(self.convs(x), 2)


class DecoderStage(nn.Module):
    def __init__(self, source, target, kernel):
        super().__init__()
        # DC has stride one; the separate upsampling doubles resolution once.
        self.deconvolution = nn.ConvTranspose2d(source, source, 3, stride=1, padding=1)
        self.convolution = ConvNormAct(source, target, kernel)

    def forward(self, x):
        return F.interpolate(self.convolution(self.deconvolution(x)), scale_factor=2, mode='bilinear', align_corners=False)


class SonarDMDCNet(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = config if isinstance(config, ModelConfig) else ModelConfig(**(config or {}))
        c = self.config
        if c.in_channels not in (1, 3) or not 2 <= c.num_classes <= 13 or len(c.widths) != 5 or min(c.widths) < 8:
            raise ValueError('Use 1/3 input bands, 2..13 total classes and five widths >=8')
        if c.tree_groups < 1 or c.tree_channels % c.tree_groups or c.edge_kernel < 1 or c.edge_kernel % 2 != 1:
            raise ValueError('Invalid tree width/groups or edge kernel')
        kernels = ((3, 1), (3, 3), (5, 5), (5, 5), (7, 7))
        self.encoders = nn.ModuleList([EncoderStage(a, b, k) for a, b, k in zip((c.in_channels, *c.widths[:-1]), c.widths, kernels)])
        self.dynamic = nn.ModuleList([DMDCConv(w) for w in c.widths[:4]])
        self.dynamic_links = nn.ModuleList([nn.Conv2d(a, b, 1) for a, b in zip(c.widths[:3], c.widths[1:4])])
        self.receptive = nn.ModuleList([AdaptiveReceptiveField(w) for w in c.widths])
        self.decoders = nn.ModuleList([DecoderStage(c.widths[i], c.widths[max(0, i-1)], (3, 3, 5, 5, 7)[i]) for i in range(5)])
        self.fusion = nn.ModuleList([FeatureFusionAttention(w, c.edge_kernel) for w in c.widths[:4]])
        self.head = nn.Conv2d(c.widths[0], c.num_classes, 1)
        self.tree = TreeOptimization(c.num_classes, c.tree_channels, c.tree_groups)
        self.apply(self.initialize)

    @staticmethod
    def initialize(module):
        if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.BatchNorm2d):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def train(self, mode=True):
        super().train(mode)
        if self.config.freeze_bn:
            for module in self.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()
        return self

    def forward(self, image):
        if image.ndim != 4 or image.shape[1] != self.config.in_channels or min(image.shape[-2:]) < 32:
            raise ValueError('Expected BCHW input, configured bands and sides >=32')
        h, w = image.shape[-2:]
        x = F.pad(image, (0, (-w) % 32, 0, (-h) % 32))
        features, previous = [], None
        for i, encoder in enumerate(self.encoders):
            x = encoder(x)
            features.append(x)
            if i < 4 and self.config.use_dmdc:
                context = x
                if previous is not None:
                    context = context+self.dynamic_links[i-1](F.avg_pool2d(previous, 2))
                previous = self.dynamic[i](context)
                x = x+previous
        skips = [block(x) if self.config.use_arfm else x for block, x in zip(self.receptive, features)]
        decoded = skips[4]
        for i in range(4, -1, -1):
            if i < 4:
                decoded = self.fusion[i](skips[i], decoded) if self.config.use_ffam else skips[i]+decoded
            decoded = self.decoders[i](decoded)
        coarse = self.head(decoded)[:, :, :h, :w]
        final = self.tree(coarse) if self.config.use_tree else coarse
        return {'logits': final, 'coarse_logits': coarse}
