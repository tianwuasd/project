# 2026-12-19｜先心代码助手6｜固定预测后的病例配对统计
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree


def paired_summary(rows, seed):
    """每病例一票。阈值校准组区间只作描述，锁定测试时复用本函数。"""
    if not rows:
        raise ValueError('没有配对病例')
    values = np.array([r['gain'] for r in rows], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError('配对收益无效')
    interval = None
    if len(values) > 1:
        draws = np.random.default_rng(seed).choice(values, size=(2000,len(values)), replace=True)
        interval = np.quantile(draws.mean(1), [.025,.975]).tolist()
    classes = {}
    for k in map(str, range(1,8)):
        delta = [r['classes'][k][2] for r in rows if k in r['classes']]
        classes[k] = dict(n=len(delta), mean=float(np.mean(delta)) if delta else None)
    return dict(cases=len(rows), mean=float(values.mean()), interval95=interval, classes=classes,
                improved=int((values>0).sum()), tied=int((values==0).sum()), worse=int((values<0).sum()),
                corrected=sum(r['corrected'] for r in rows), harmed=sum(r['harmed'] for r in rows),
                both_wrong=sum(r['both_wrong'] for r in rows))


def surface_distance(pred, truth, label, spacing):
    """体素中心对称平均边界距离，毫米。缺失表面不计分，忽略区边缘不参与。"""
    if pred.shape != truth.shape or pred.ndim != 3 or np.shape(spacing) != (3,) or not (
            np.isfinite(spacing).all() and np.min(spacing) > 0):
        raise ValueError('边界评价网格无效')
    footprint = ndimage.generate_binary_structure(3,1)
    valid = ndimage.binary_erosion(truth>=0, structure=footprint, border_value=0)

    def surface(array):
        mask = array == label
        edge = valid & mask & ~ndimage.binary_erosion(mask, structure=footprint)
        return np.argwhere(edge)*spacing

    p, t = surface(pred), surface(truth)
    if not len(p) or not len(t):
        return None
    return float((cKDTree(p).query(t)[0].mean()+cKDTree(t).query(p)[0].mean())/2)


def fixed_study(cases, seed, explored):
    """逐例消费已还原且同 ROI 的四组原生 ZYX 输出，禁止按测试结果重选阈值。"""
    from .refinement_native import compare
    rows = {}
    for name, arms, truth, mask, spacing, unknown in cases:
        if name in rows or set(arms) != {'base','direct','intensity','geometry'}:
            raise ValueError('病例重复或预测组不完整')
        if mask.dtype.kind != 'b' or any(x.shape != truth.shape for x in [mask, *arms.values()]):
            raise ValueError('病例掩膜或预测不同网格')
        rows[name] = {}
        for arm, prediction in arms.items():
            report = compare(arms['base'], prediction, truth, mask, unknown)
            report['boundary_mm'] = {k:surface_distance(prediction, truth, int(k), spacing)
                                     for k in report['classes']}
            rows[name][arm] = report
    if not rows:
        raise ValueError('缺少锁定测试病例')
    def summarize(names):
        if not names:
            return None
        return {arm:paired_summary([rows[k][arm] for k in sorted(names)], seed)
                for arm in ('base','direct','intensity','geometry')}
    return dict(cases=rows, all_cases=summarize(rows), explored=sorted(set(rows)&set(explored)),
                excluding_explored=summarize(set(rows)-set(explored)))
