"""Target-machine numerical checks. NOT executed during source preparation.

Run explicitly: python tools/check_runtime.py --device cuda:0
These are implementation checks, not paper-result reproduction experiments.
"""
import argparse
import io
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from gpu_runtime import Precision, require_device
from sonar_dmdc.model import SonarDMDCNet
from sonar_dmdc.tree import TreeOptimization, minimum_partition, make_topology
from sonar_dmdc.losses import boundary_loss
from sonar_dmdc.labels import decode_label
from sonar_dmdc.metrics import SegmentationMetrics, ForegroundPR
from sonar_dmdc.inference import predict
from sonar_dmdc.data import assert_disjoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    device = require_device(args.device)
    torch.manual_seed(7)
    precision = Precision(device, 'fp32')
    # Strongly connected labels 1,2 stay together; background has a fixed root.
    cm = [[20,0,0,0],[0,20,100,1],[0,100,20,1],[0,1,1,20]]
    assert minimum_partition([1,2,3], cm) == ([1,2],[3])
    topology = make_topology(4, cm)
    assert topology[0]['left'] == [0] and len(topology) == 3
    assert all(node['parent'] < index for index,node in enumerate(topology))
    tree = TreeOptimization(4, 32, 32).to(device).eval()
    coarse = torch.randn(2,4,9,11,device=device)
    assert torch.equal(tree(coarse), coarse)
    tree.configure(cm)
    result = tree(coarse)
    # The tree's path products form normalized leaf probabilities.
    assert torch.allclose((result-coarse).softmax(1).sum(1), torch.ones_like(coarse[:,0]), atol=1e-5)
    assert torch.allclose((result-coarse).exp().sum(1), torch.ones_like(coarse[:,0]), atol=2e-5)
    buffer = io.BytesIO()
    torch.save(tree.state_dict(),buffer)
    buffer.seek(0)
    restored = TreeOptimization(4,32,32).to(device).eval()
    restored.load_state_dict(torch.load(buffer,map_location=device,weights_only=True))
    assert bool(restored.ready) and torch.equal(restored.membership,tree.membership)
    assert torch.allclose(restored(coarse),result,atol=1e-6)
    model = SonarDMDCNet({'widths':(8,16,24,32,48),'tree_channels':32,'tree_groups':32}).to(device)
    model.tree.configure([[10 if i==j else 1 for j in range(6)] for i in range(6)])
    model.train()
    image = torch.rand(2,3,65,73,device=device)
    target = torch.randint(0,6,(2,65,73),device=device)
    target[:,:4] = 255
    output = model(image)
    assert output['logits'].shape == (2,6,65,73)
    loss,_ = boundary_loss(output,target,boundary_window=7,ssim_window=5)
    assert torch.isfinite(loss) and loss > 0
    loss.backward()
    for prefix in ('dynamic.','receptive.','fusion.','tree.heads.'):
        gradients=[p.grad for n,p in model.named_parameters() if n.startswith(prefix)]
        assert gradients and all(g is not None and torch.isfinite(g).all() for g in gradients), prefix
    # Ignore pixels must not change the loss or local structural statistics.
    a = torch.randn(1,3,17,19,device=device,requires_grad=True)
    y = torch.randint(0,3,(1,17,19),device=device)
    y[:,:5]=255
    b = a.detach().clone()
    b[:,:,:5] += torch.randn_like(b[:,:,:5])*20
    first,_ = boundary_loss({'logits':a},y,boundary_window=7,ssim_window=5)
    second,_ = boundary_loss({'logits':b},y,boundary_window=7,ssim_window=5)
    assert torch.allclose(first,second,atol=1e-6)
    void,_ = boundary_loss({'logits':a},torch.full_like(y,255))
    assert void.item() == 0
    void.backward()
    assert a.grad is not None and a.grad.abs().sum() == 0
    decoded=decode_label(np.array([[0,255,128,1]],dtype=np.uint8),{'num_classes':2,'label_mode':'binary'})
    assert decoded.tolist()==[[0,1,255,1]]
    meter=SegmentationMetrics(2)
    meter.update(np.array([[0,1],[1,1]]),np.array([[0,0],[1,255]]))
    metrics=meter.results()
    assert abs(metrics['pa']-2/3)<1e-8 and abs(metrics['mpa']-.75)<1e-8
    assert abs(metrics['miou']-.5)<1e-8 and abs(metrics['fwiou']-.5)<1e-8
    curve=ForegroundPR()
    curve.update(np.array([[0.,.5,1.]]),np.array([[0,1,1]]))
    pr=curve.results()
    assert pr['precision'][50]==1 and pr['recall'][50]==1 and pr['recall'][100]==.5
    try:
        assert_disjoint([{'image':'a','mask':'b','group':'scene'}],[{'image':'c','mask':'d','group':'scene'}])
    except ValueError:
        pass
    else:
        raise AssertionError('Scene leakage was not rejected')
    model.eval()
    probabilities=predict(model,torch.rand(3,47,53),precision,size=32,mode='tile',overlap=8)
    assert probabilities.shape==(6,47,53) and torch.isfinite(probabilities).all()
    assert torch.allclose(probabilities.sum(0),torch.ones(47,53),atol=2e-5)
    if device.type=='cuda':
        torch.cuda.synchronize(device)
    print('Passed target-machine shape/gradient/tree/loss/labels/metrics/tiling checks on',device)


if __name__ == '__main__':
    main()
