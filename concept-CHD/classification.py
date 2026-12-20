"""2026-12-20 先心代码助手1-2。固定阈值的多标签测试汇总，不用测试数据调参。"""
from math import sqrt


def ratio(num, den):
    return num / den if den else None


def binary(tn, fp, fn, tp, squared):
    n = tn + fp + fn + tp
    recall = ratio(tp, tp + fn)
    specificity = ratio(tn, tn + fp)
    balanced = None if recall is None or specificity is None else (recall + specificity) / 2
    return dict(matrix=[[tn, fp], [fn, tp]], n=n, accuracy=ratio(tp + tn, n),
                precision=ratio(tp, tp + fp), recall=recall, specificity=specificity,
                npv=ratio(tn, tn + fn), f1=ratio(2*tp, 2*tp + fp + fn),
                jaccard=ratio(tp, tp + fp + fn), balanced_accuracy=balanced,
                mcc=ratio(tp*tn - fp*fn, sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))),
                brier=ratio(squared, n))


def summarize(columns):
    """Each column contains only supervised (binary target, probability) pairs."""
    rows = {}
    pooled = [0, 0, 0, 0, 0.]
    for name, pairs in columns.items():
        counts = [0, 0, 0, 0, 0.]
        for y, prob in pairs:
            if y not in (0, 1) or type(prob) not in (int, float) or not 0 <= prob <= 1:
                raise ValueError('测试标签或概率异常')
            counts[2*int(y) + int(prob >= .5)] += 1
            counts[4] += (prob-y)**2
        if sum(counts[:4]):
            rows[name] = binary(*counts)
            pooled = [a+b for a,b in zip(pooled,counts)]
    micro = binary(*pooled)
    macro, valid = {}, {}
    for key in micro.keys() - {'matrix','n'}:
        values = [row[key] for row in rows.values() if row[key] is not None]
        macro[key] = ratio(sum(values), len(values))
        valid[key] = len(values)
    return dict(threshold=.5, per_label=rows, micro=micro, macro=macro, macro_columns=valid)
