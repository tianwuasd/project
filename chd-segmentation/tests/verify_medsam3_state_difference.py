import argparse
import json
from pathlib import Path
import sys

import torch
import yaml

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from chd_segmentation.artifacts.store import write_json
from chd_segmentation.models.medsam3.checkpoints import checkpoint_path,require_lora_state
from chd_segmentation.training.checkpoint import tensors_equal


def differences(left,right,prefix=''):
    if isinstance(left,torch.Tensor):
        if left.shape != right.shape or left.dtype != right.dtype:
            raise ValueError('状态结构不同：'+prefix)
        if not torch.equal(left,right):
            delta = (left.double()-right.double()).abs()
            return [dict(name=prefix,max_abs=delta.max().item(),mean_abs=delta.mean().item(),
                changed=int(torch.count_nonzero(delta)),elements=delta.numel())]
        return []
    if isinstance(left,dict):
        if left.keys() != right.keys():
            raise ValueError('状态键不同：'+prefix)
        return [item for key in left for item in differences(left[key],right[key],prefix+'/'+str(key))]
    if isinstance(left,(list,tuple)):
        if type(left) != type(right) or len(left) != len(right):
            raise ValueError('状态序列不同：'+prefix)
        return [item for index,(a,b) in enumerate(zip(left,right,strict=True))
                for item in differences(a,b,prefix+'/'+str(index))]
    return [] if left == right else [dict(name=prefix,left=left,right=right)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',required=True)
    args = parser.parse_args()
    root = Path(args.root).resolve(strict=True)
    config = yaml.safe_load((root/'base.yaml').read_text(encoding='utf-8'))
    initial = torch.load(config['lora_weights'],map_location='cpu',weights_only=True)
    result = {}
    for name in ('latest','best'):
        left = torch.load(checkpoint_path(root/('work/control/'+name+'.pt')),map_location='cpu',weights_only=True)
        right = torch.load(checkpoint_path(root/('work/split/'+name+'.pt')),map_location='cpu',weights_only=True)
        require_lora_state(left['lora'],initial)
        require_lora_state(right['lora'],initial)
        groups = {}
        for key in ('lora','optimizer','scheduler','rank_rng'):
            records = differences(left[key],right[key],key)
            tensor_records = [row for row in records if 'max_abs' in row]
            groups[key] = dict(exact=tensors_equal(left[key],right[key]),different_records=len(records),
                max_abs=max([row['max_abs'] for row in tensor_records],default=0),
                largest=sorted(tensor_records,key=lambda row:row['max_abs'],reverse=True)[:5],
                scalar_differences=[row for row in records if 'max_abs' not in row][:5])
        result[name] = dict(steps=[left['step'],right['step']],best_loss=[left['best_loss'],right['best_loss']],
            lora_structure_verified=True,groups=groups)
        del left,right
    write_json(root/'state-difference.json',result)
    print(json.dumps(result,ensure_ascii=False))


if __name__ == '__main__':
    main()
