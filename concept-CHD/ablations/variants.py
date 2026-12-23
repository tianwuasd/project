# 2026-12-22 先心代码助手。E3 的概念读出、多视图分歧与患者排除原型。
import math

import torch
from torch import nn
from torch.nn import functional as F


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _scale(x, back):
    return x.detach() + back * (x - x.detach())


def _capture(reader, name):
    def capture(module, args, output):
        if module.training:
            setattr(reader, name, args[0].detach())
    return capture


def _labels(net, b):
    # 医学只监督已记录阳性，数学只监督原有效位置。
    valid_c = b['weak'].bool() & net.input_axis[:134]
    valid_m = b['m_mask'].bool() & net.input_axis[134:]
    known = torch.cat((valid_c, valid_m), dim=1)
    y = torch.cat((valid_c.to(b['m'].dtype), b['m']), dim=1)
    y = torch.where(known, y, 0.).to(net.b_Y)
    _check(((y == 0) | (y == 1)).all(), '有效概念须为二值')
    return y, known


def attach(net, arm, tr):
    _check(arm in ('B2', 'C1', 'C2', 'C4') and not hasattr(net, 'reader'), '读出配置')
    _check(net.input_axis.shape == (171,) and int(net.input_axis.sum()) == 159, '概念轴')
    _check(net.spec['mode'] == 3 and net.spec['back'] == .1 and net.cfg['yy_scale'] > 0,
           '须使用方向方案三、回传系数0.1及YY')
    r = net.reader = nn.Module()
    r.arm = arm
    r.training_index = tr['patient_index']
    r.ready = False
    if arm == 'C1':
        r.increment = nn.Parameter(net.b_Y.new_zeros(3))
    elif arm == 'C2':
        # 无偏置的线性层从零开始，不消耗原训练随机流。
        r.ct = nn.Parameter(net.b_Y.new_zeros(171, tr['v'].shape[1]))
        r.field = nn.Parameter(net.b_Y.new_zeros(171, 2 * tr['f'].shape[1]))
        r.increment = nn.Parameter(net.b_Y.new_zeros(2))
        net.P_f.register_forward_hook(_capture(r, 'values'))
        net.P_m.register_forward_hook(_capture(r, 'masks'))
        _, known = _labels(net, tr)
        weights = known * tr['patient_weight'][:, None]
        r.register_buffer('mass', weights.sum(0))
    elif arm == 'C4':
        r.groups = [list(js) for js in net.group_js if len(js) > 1]
        _check(list(map(len, r.groups)) == [2, 2, 5, 3], '亚型分组')
        # 三个共享增量系数分别对应医学、数学和疾病亚型。
        r.increment = nn.Parameter(net.b_Y.new_zeros(3))
        y, active = _labels(net, tr)
        classes = torch.cat((active * y, active[:, 134:] * (1 - y[:, 134:]),
                             tr['y'].to(y)), dim=1)
        _check(classes.shape == (len(y), 229), '原型轴')
        w = classes * tr['patient_weight'][:, None]
        ids, inverse = torch.unique(r.training_index, sorted=True, return_inverse=True)
        # 同一患者的多张扫描在每个原型内合计一份权重。
        mass = w.new_zeros(len(ids), w.shape[1]).index_add_(0, inverse, w)
        weight = w / mass[inverse].clamp_min(1.e-8)
        r.register_buffer('weight', weight)
        r.register_buffer('counts', (mass > 0).sum(0))
        r.register_buffer('ids', ids)
        r.register_buffer('own', r.training_index[None, :] == ids[:, None])
        r.register_buffer('present', mass > 0)


def _identity(net, b):
    r = net.reader
    return net.training or b['patient_index'] is r.training_index


def _views(net, o, b):
    r = net.reader
    if net.training:
        values, masks = r.values, r.masks
        _check(values.shape == masks.shape == b['f'].shape, '本批实际输入')
        r.values = r.masks = None
    else:
        masks = b['f_mask'].to(b['f'])
        values = torch.where(masks.bool(), b['f'], 0.)
    ct = F.linear(b['v'], r.ct)
    field = F.linear(torch.cat((values, masks), dim=1), r.field)
    o['view_logits'] = (ct, field)
    # 两个独立预测头只由概念证据训练。联合概率保留原疾病梯度比例。
    probs = torch.stack((ct.detach().sigmoid(), field.detach().sigmoid(),
                         _scale(o['p'], net.spec['back'])), dim=-1)
    width = probs.amax(-1) - probs.amin(-1)
    p = probs.mean(-1).clamp(1.e-6, 1 - 1.e-6)
    entropy = -(p * p.log() + (1 - p) * torch.log1p(-p)) / math.log(2)
    o['view_disagreement'] = torch.stack((width, entropy), dim=-1)
    return (o['view_disagreement'] @ r.increment) * (r.mass > 0)


def _unit(net, p):
    r = net.reader
    return F.normalize(((p - r.mean) / r.sd) * net.input_axis, dim=1)


def _prototype(net, o, b):
    r = net.reader
    z = _unit(net, _scale(o['p'], net.spec['back']))
    dots = z @ r.sums
    n = r.counts.expand(len(z), -1)
    if _identity(net, b):
        # 索引只在训练折内有效。扣除同一患者的全部扫描和对应计数。
        idx = torch.searchsorted(r.ids, b['patient_index'])
        _check(torch.equal(r.ids[idx], b['patient_index']), '训练患者索引不匹配')
        dots = dots - ((z @ r.reference.T) * r.own[idx]) @ r.weight
        n = n - r.present[idx].long()
    valid = n > 0
    sim = torch.where(valid, dots / n.clamp_min(1), 0.)
    paired = valid[:, 134:171] & valid[:, 171:208]
    contrast = (sim[:, 134:171] - sim[:, 171:208]) * paired
    o['proto_y'] = (sim[:, 208:], valid[:, 208:])
    o['proto_c'] = torch.cat((sim[:, :134], contrast), dim=1)
    return torch.cat((r.increment[0] * sim[:, :134], r.increment[1] * contrast), dim=1)


def _read(net, o, raw, b):
    r = net.reader
    if r.arm == 'B2':
        return _scale(o['r'], net.spec['back'])
    base = _scale(raw, net.spec['back'])
    if r.arm == 'C1':
        evidence = o['direction_evidence']
        d = torch.cat((evidence['d'][:, :134], 2 * o['p'][:, 134:] - 1), dim=1)
        u = torch.cat((evidence['u'][:, :134], o['uncertainty'][:, 134:]), dim=1)
        signals = torch.stack((2 * o['p'] - 1, d, u.detach()), dim=-1)
        change = _scale(signals, net.spec['back']) @ r.increment
    elif r.arm == 'C2':
        change = _views(net, o, b)
    else:
        change = _prototype(net, o, b)
    o['unknown_change'] = change * (o['state'] == 0) * net.input_axis
    return base + o['unknown_change']


@torch.no_grad()
def refresh(net, o, raw, tr):
    r = net.reader
    _check(not net.training and tr['patient_index'] is r.training_index, '仅刷新干净训练折')
    if r.arm == 'C4':
        p = o['p']
        r.mean = p.mean(0)
        r.sd = p.std(0, unbiased=False).clamp_min(.05)
        r.reference = _unit(net, p)
        r.sums = r.reference.T @ r.weight
    value = _read(net, o, raw, tr)
    _check(value.shape == (len(tr['v']), 171) and torch.isfinite(value).all(), '读出统计')
    net.cy_mu.copy_(value.mean(0))
    net.cy_sd.copy_(value.std(0, unbiased=False).clamp_min(.05))
    r.ready = True


def _subtypes(net, o, q):
    # 仅改变条件亚型排序，按组保持相对于 Others 的 logsumexp。
    sim, valid = o['proto_y']
    result = q.clone()
    for js in net.reader.groups:
        ok = valid[:, js]
        eligible = ok.sum(1, keepdim=True) >= 2
        z = q[:, js]
        diff = net.reader.increment[2] * sim[:, js] * ok * eligible
        new = z + diff
        shift = new.logsumexp(1, keepdim=True) - z.logsumexp(1, keepdim=True)
        result[:, js] = new - shift
    return result


def predict(net, o, raw, b):
    _check(net.reader.ready, '需先按训练折刷新统计')
    value = _read(net, o, raw, b)
    x = o['x'] = ((value - net.cy_mu) / net.cy_sd) * net.input_axis
    q = net.drop(x * net.spec['gain']) @ net.relations['CY']() + net.b_Y
    q = q + net.cfg['yy_scale'] * (q.sigmoid() @ net.relations['YY']())
    if net.reader.arm == 'C4':
        q = _subtypes(net, o, q)
    _check(q.shape == (len(raw), 21) and torch.isfinite(q).all(), '疾病分数无效')
    return q


def loss(net, o, b, epoch):
    if net.reader.arm != 'C2':
        return o['p'].new_zeros(()), {}
    y, valid = _labels(net, b)
    weight = (valid & (net.reader.mass > 0)) * b['patient_weight'][:, None]
    mass = weight.sum(0)
    # 仅对本批有监督的列取宏平均。外层单独施加辅助项系数。
    terms = {}
    for name, z in zip(('ct', 'field'), o['view_logits']):
        value = F.binary_cross_entropy_with_logits(z, y, reduction='none')
        per_col = (weight * value).sum(0) / mass.clamp_min(1.e-8)
        per_col = per_col * (mass > 0)
        for family, axis, factor in (('medical', slice(None, 134), .05),
                                     ('math', slice(134, None), 1.)):
            count = (mass[axis] > 0).sum().clamp_min(1)
            terms[name + '_' + family] = .5 * factor * per_col[axis].sum() / count
    return sum(terms.values()), terms


def _stats(x):
    return dict(n=x.numel(), mean=float(x.mean()) if x.numel() else None,
                sd=float(x.std(unbiased=False)) if x.numel() else None)


@torch.no_grad()
def summary(net, o, b):
    r = net.reader
    report = dict(arm=r.arm, inputs=int(net.input_axis.sum()), sd_floor=.05,
                  parameters=sum(p.numel() for p in r.parameters()))
    if r.arm == 'B2':
        report['concept_logit'] = _stats(o['r'][:, net.input_axis])
        return report
    unknown = (o['state'] == 0) & net.input_axis
    report.update(increment=r.increment.tolist(), unknown_change=_stats(o['unknown_change'][unknown]))
    if r.arm == 'C2':
        y, valid = _labels(net, b)
        known = valid & (r.mass > 0)
        report['train_supported'] = int((r.mass > 0).sum())
        report['view_order'] = ['CT', 'F+mask', 'joint']
        report['increment_order'] = ['max_minus_min', 'entropy_of_mean_base2']
        report['views'] = {}
        for family, sl in (('medical', slice(None, 134)), ('math', slice(134, None))):
            ok = unknown[:, sl] & (r.mass[sl] > 0)
            disagreement = o['view_disagreement'][:, sl][ok]
            block = dict(width=_stats(disagreement[:, 0]), entropy=_stats(disagreement[:, 1]))
            for name, z in zip(('ct', 'field', 'joint'), (*o['view_logits'], o['r'])):
                mask = known[:, sl]
                w = (mask * b['patient_weight'][:, None]).sum()
                value = F.binary_cross_entropy_with_logits(z[:, sl], y[:, sl], reduction='none')
                total = (value * mask * b['patient_weight'][:, None]).sum()
                block[name] = dict(observed=int(mask.sum()), patient_mass=float(w),
                                   bce=float(total / w) if w > 0 else None,
                                   unknown_score=_stats(z[:, sl].sigmoid()[ok]))
            report['views'][family] = block
    elif r.arm == 'C4':
        report['increment_order'] = ['medical_positive', 'math_positive_minus_negative', 'subtype']
        report.update(exclude_same_patient=_identity(net, b), train_patients=len(r.ids),
                      medical_positive=int((r.counts[:134] > 0).sum()),
                      math_both=int(((r.counts[134:171] > 0) & (r.counts[171:208] > 0)).sum()),
                      disease_support=r.counts[208:].tolist(),
                      medical_similarity=_stats(o['proto_c'][:, :134][unknown[:, :134]]),
                      math_contrast=_stats(o['proto_c'][:, 134:][unknown[:, 134:]]))
    elif r.arm == 'C1':
        report['increment_order'] = ['2p-1', 'direction', 'uncertainty']
    return report
