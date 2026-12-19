import argparse
import math
import time
from pathlib import Path

import torch

import losses
from cohort import cohort
from engine import select
from model import Relation


def check():
    start = time.monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument('--labels', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--coverage', type=Path)
    args = parser.parse_args()
    args.command, args.experiment = 'audit', 'E2'
    args.features = Path(__file__).with_name('volumes.csv')
    torch.set_num_threads(2)
    d = cohort(args)
    b = d['batch']
    if args.coverage is None:
        assert b['y_weight'].sum() == 0 and not d['masks']['CY'].any()
    if 'label_version' not in d['statistics']:
        assert d['statistics']['raw_m_training_valid'] == 20902
        assert len(d['statistics']['eligible_m']) == 28
    held = torch.tensor([s!='train' for s in d['split']])
    assert not b['f_mask'][held].any() and not b['f'][held].any()
    assert b['f'].size(1) == 5 and torch.isfinite(b['f']).all()
    idx = [i for i, role in enumerate(d['split']) if role == 'train'
           and b['weak'][i].any() and b['m_mask'][i].any() and b['f_mask'][i].any()][:2]
    assert len(idx) == 2
    batch = select(b, idx)
    loaded = time.monotonic()
    # 在解析零点检查真实测量的 Smooth L1 梯度与有效列分母。
    x = torch.zeros_like(batch['f'], requires_grad=True)
    aux = losses.auxiliary_loss(x, batch)
    weight = batch['patient_weight'][:,None] * batch['f_mask']
    denom = weight.sum(0)
    active = denom > 0
    expected = -batch['f'].clamp(-1,1) * weight / denom.masked_fill(~active,1) / active.sum()
    torch.testing.assert_close(torch.autograd.grad(aux, x)[0], expected)
    assert losses.auxiliary_loss(x[:0], select(batch, slice(0,0))) is None
    # 在交叉熵解析零点检查真实监督掩码，不生成视觉向量或预测。
    r = torch.zeros(2, 171, requires_grad=True)
    base = losses._columns(r[:,134:], batch['m'], batch['m_mask'], batch['patient_weight'])
    assert abs(float(base.detach()) - math.log(2)) < 1e-6
    mgrad, = torch.autograd.grad(base, r)
    assert torch.equal(mgrad[:,134:] != 0, batch['m_mask'].bool())
    w = batch['weak'] * batch['patient_weight'][:, None]
    weak = losses.weak_bce(r[:,:134], batch['weak'], batch['patient_weight'])
    grad, = torch.autograd.grad(weak, r)
    torch.testing.assert_close(grad[:,:134], -.5*w/w.sum())
    cc = Relation(d['priors']['CC'], d['masks']['CC'], square=True)
    assert not cc().diagonal().any()
    assert len(cc.delta) == int(d['masks']['CC'].sum())
    assert len(cc.delta) > 0
    print(dict(metadata_seconds=loaded-start, loss_seconds=time.monotonic()-loaded,
               records=len(idx), medical_gradients=int(grad.count_nonzero()),
               auxiliary_gradients=int(expected.count_nonzero()), allowed=len(cc.delta)))


if __name__ == '__main__':
    check()
