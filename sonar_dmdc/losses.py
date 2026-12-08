"""Ignore-aware weighted one-vs-rest BCE and local structural similarity."""
import math
import torch
from torch.nn import functional as F


def local_mean(value, valid, size):
    denominator = F.avg_pool2d(valid, size, stride=1, padding=size//2)
    numerator = F.avg_pool2d(value*valid, size, stride=1, padding=size//2)
    return numerator/denominator.clamp_min(1e-8)


def boundary_loss(output, target, alpha=.5, gamma=5., boundary_window=31, ssim_window=11, ignore_index=255):
    if not 0 <= alpha <= 1 or gamma < 0 or min(boundary_window, ssim_window) < 1 or boundary_window % 2 != 1 or ssim_window % 2 != 1:
        raise ValueError('Invalid boundary loss settings')
    logits = output['logits'].float()
    valid = (target != ignore_index)[:, None].float()
    if not valid.any():
        zero = logits.sum()*0
        return zero, {'wbce': 0., 'ssim': 0.}
    labels = target.masked_fill(target == ignore_index, 0)
    one_hot = F.one_hot(labels, logits.shape[1]).permute(0, 3, 1, 2).float()*valid
    probability = logits.softmax(1)
    boundary = (local_mean(one_hot, valid, boundary_window)-one_hot).abs()
    weights = (1+gamma*boundary)*valid
    p = probability.clamp(1e-6, 1-1e-6)
    # Softmax probabilities form mutually exclusive labels; binary terms are
    # evaluated one-vs-rest to extend the article's binary expression.
    bce = -(one_hot*p.log()+(1-one_hot)*torch.log1p(-p))/math.log(2.)
    wbce = (bce*weights).sum()/weights.sum().clamp_min(1e-8)
    mx, my = local_mean(probability, valid, ssim_window), local_mean(one_hot, valid, ssim_window)
    vx = (local_mean(probability.square(), valid, ssim_window)-mx.square()).clamp_min(0)
    vy = (local_mean(one_hot.square(), valid, ssim_window)-my.square()).clamp_min(0)
    cov = local_mean(probability*one_hot, valid, ssim_window)-mx*my
    c1, c2 = .01**2, .03**2
    ssim = ((2*mx*my+c1)*(2*cov+c2))/((mx.square()+my.square()+c1)*(vx+vy+c2)).clamp_min(1e-8)
    structural = ((1-ssim)*valid).sum()/(valid.sum()*logits.shape[1]).clamp_min(1e-8)
    loss = alpha*wbce+(1-alpha)*structural
    return loss, {'wbce': float(wbce.detach()), 'ssim': float(structural.detach())}
