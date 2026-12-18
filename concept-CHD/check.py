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
    args = parser.parse_args()
    args.experiment, args.coverage = 'E3', None
    args.features = Path(__file__).with_name('volumes.csv')
    torch.set_num_threads(2)
    d = cohort(args)
    b = d['batch']
    assert b['y_weight'].sum() == 0 and not d['masks']['CY'].any()
    assert d['statistics']['raw_m_training_valid'] == 20902
    assert len(d['statistics']['eligible_m']) == 28
    assert b['f'].size(1) == 5 and torch.isfinite(b['f']).all()
    idx = [i for i, role in enumerate(d['split']) if role == 'train'
           and b['weak'][i].any() and b['m_mask'][i].any()][:2]
    assert len(idx) == 2
    batch = select(b, idx)
    loaded = time.monotonic()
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
               rows=idx, nonzero_weak_grad=int(grad.count_nonzero()), allowed=len(cc.delta)))


if __name__ == '__main__':
    check()
