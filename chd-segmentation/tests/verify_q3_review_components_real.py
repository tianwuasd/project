# 2026-11-30｜GPT-6｜代码助手2｜真实区域的许可集合、参考边界和缺标辅助监督。
from pathlib import Path
from unittest import TestCase

import numpy as np
import torch
from torch.nn import functional as F


def verify(entry,row,guard):
    from chd_segmentation.models.workflow import options
    from chd_segmentation.datasets.manifest import LABELS as NATIVE
    from chd_segmentation.models.q_route1.adapter import allowed
    from chd_segmentation.models.q_route1.events import CLASSES
    from chd_segmentation.models.q_route1.geometry import crop_local_input,sample_context
    from chd_segmentation.models.q3.space import LABELS,VESSELS
    from chd_segmentation.models.q3.dataset import canonical_labels,canonical_support,unannotated_labels
    from chd_segmentation.models.q3.l1.config import NAMES,configure
    from chd_segmentation.models.q3.l1.targets import PAIRS,build_targets
    from chd_segmentation.models.q3.l1.inputs import targets
    from chd_segmentation.models.q3.l1.space import local_affine,SUPERVISION
    from chd_segmentation.models.q3.l1.network import LocalizerL1
    from chd_segmentation.models.q3.dense import DenseModel
    from chd_segmentation.models.q3.supervision import field_losses
    from chd_segmentation.models.q3.cpu_prepare import label_support
    project = Path(__file__).resolve().parents[1]
    cfg = options(project/'configs/models/q3_a_l1.yaml',dict(device='cpu',technical=True,
        cpu_preparation=dict(enabled=False)))
    cfg['localizer'] = configure(dict(mode='landmark_l1',enabled_tasks=[0,1,4]),project)
    native = tuple(NATIVE['imagechd'])
    raw,unknown = canonical_labels(entry['label'],entry['unknown_classes'],native)
    canonical = dict(entry,label=raw,unknown_classes=unknown)
    old = allowed(raw,unknown,'chd1282')
    support = canonical_support(raw,unknown,order=CLASSES)
    np.testing.assert_array_equal(support,old)
    assert PAIRS==(((1,2),(6,)),((7,),(2,6)),((8,),(3,4,9,10)),((9,10),(3,4)),((1,),(2,)),None)
    expected = build_targets(old,raw>=0,entry['processed_spacing'],cfg['localizer'])
    actual = targets(canonical,row,cfg,guard,'localizer',{})
    for key in ('heat','mask','offset','offset_mask'):
        torch.testing.assert_close(actual[key],expected[key],rtol=0,atol=0)
    assert actual['states']==expected['states']
    # 实际工作坐标不能标成RAS真值；此输入只验证拒绝路径，不登记临床地标。
    point = local_affine(entry,(0,0,0),row)[:3,3].tolist()
    invalid = {entry['case_id']:{NAMES[0]:dict(state='present',points_mm=[point],
        source='invalid_ras_contract_check_using_working_point')}}
    with TestCase().assertRaisesRegex(ValueError,'独立RAS毫米参考'):
        targets(canonical,row,cfg,guard,'localizer',invalid)
    unknown_reference = {entry['case_id']:{NAMES[0]:dict(state='unknown',source='no_independent_reference')}}
    unknown_target = targets(canonical,row,cfg,guard,'localizer',unknown_reference)
    assert unknown_target['states'][0]=='unknown' and not unknown_target['mask'][:,0].any()
    torch.manual_seed(20261130)
    locator = LocalizerL1().eval()
    with torch.no_grad():
        located = locator(torch.from_numpy(entry['image'])[None],torch.ones_like(torch.from_numpy(entry['image'])[None]))
    inside = raw>0
    if not inside.any():
        raise ValueError('真实局部区域没有已标注前景，停止本轮')
    from scipy.ndimage import distance_transform_edt
    center = np.array(np.unravel_index(distance_transform_edt(inside).argmax(),raw.shape))
    start = tuple(np.clip(center-8,0,np.maximum(0,np.array(raw.shape)-16)))
    section = tuple(slice(s,s+16) for s in start)
    truth = raw[section]
    probability = F.one_hot(torch.from_numpy(raw.astype(np.int64).clip(0)),11).permute(3,0,1,2)[None].float()
    probability = probability[:,[LABELS.index(name) for name in CLASSES]]
    inputs,editable = crop_local_input(entry['image'],probability,start,16)
    inputs[:,1:12] = inputs[:,[1+CLASSES.index(name) for name in LABELS]]
    context = sample_context(located['features'],np.array(start)+7.5,feature_origin=.5,feature_stride=16,samples=2)
    model = DenseModel(cfg['q3'],LABELS).eval()
    matrix = local_affine(entry,start,row)
    out = model(inputs,context,editable,matrix,'real-component',located['features'].mean((2,3,4)))
    subset = label_support(cfg,guard,canonical,truth,unknown,'local')
    missing = unannotated_labels(native,entry['unknown_classes'])
    legacy = field_losses(out,subset,editable,matrix,LABELS,{},cfg['q3'])
    fields = field_losses(out,subset,editable,matrix,LABELS,{},cfg['q3'],unannotated=missing)
    torch.testing.assert_close(fields['seg'][0],legacy['seg'][0],rtol=0,atol=0)
    assert fields['seg'][1]==legacy['seg'][1]
    assert all('dice_'+name not in fields for name in missing)
    assert all('dice_'+name in fields for name in LABELS[1:] if name not in missing)
    checked = []
    for key in ('center','end','junction','radius'):
        if key not in fields:
            continue
        gradient, = torch.autograd.grad(fields[key][0],out[key],retain_graph=True)
        assert all(not torch.count_nonzero(gradient[:,k]) for k,name in enumerate(VESSELS) if name in missing)
        checked.append(key)
    total = sum(value/count for value,count in fields.values())
    if not torch.isfinite(total):
        raise ValueError('实际局部损失非有限')
    total.backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert 'center' in checked and gradients and all(torch.isfinite(value).all() for value in gradients)
    return dict(canonical_support_equal=True,locator_targets_equal=True,ras_present_rejected=True,
        unknown_without_affine=True,local_size=16,unannotated=list(missing),ce_unchanged=True,
        missing_dice_excluded=True,auxiliary_gradient_checks=checked,finite_backward=True,
        fields={key:int(count) for key,(_,count) in fields.items()},supervision=SUPERVISION,
        models_initialized=2,formal_weights_loaded=0,updates=0,
        probability_source='real_label_one_hot_for_component_interface_only')
