import csv
import hashlib
import json
import math
from pathlib import Path

import torch

from data import load_data
from encoding_ct import digest, prompts


def signature(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read_table(path, columns):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != columns:
            raise ValueError(f'列名及顺序需要为 {columns}')
        rows = list(reader)
    if not rows or any(None in row or None in row.values() for row in rows):
        raise ValueError('清单为空或行宽错误')
    return rows


def approved_features(labels, path):
    import openpyxl

    if path is None:
        raise ValueError('需要人工审核的特征名单')
    rows = read_table(path, ['feature_id', 'independent_of_M', 'reason'])
    book = openpyxl.load_workbook(labels / 'feature_dictionary.xlsx', read_only=True, data_only=True)
    pool = {r[0] for r in book['Auxiliary features'].values if len(r) >= 6 and r[5] == 'Auxiliary' and r[2] != 'category'}
    book.close()
    keys = [r['feature_id'] for r in rows]
    if set(keys) - pool or any(r['independent_of_M'] != 'yes' or not r['reason'].strip() for r in rows):
        raise ValueError('只允许经独立性审核、有理由的辅助数值项')
    return keys


def cohort(args):
    auxiliary = args.experiment == 'E2' and args.command in ('audit','train','evaluate')
    names = approved_features(args.labels, args.features) if auxiliary or args.experiment == 'E3' else []
    if not names and args.features:
        raise ValueError('当前入口不接受分割特征')
    d = load_data(args.labels, args.run, names, args.coverage, train_targets=auxiliary and args.command=='audit',
                  hide_test=auxiliary and args.command=='train')
    stats = d['statistics']
    if stats.get('label_version') in ('2026-12-19_v2.0','2026-12-19_v2.1','2026-12-19_v2.2'):
        ordinary = stats['label_version']=='2026-12-19_v2.2'
        field = 'positive_training_types' if ordinary else 'weak_training_types'
        expected = dict(exact_term=215,mapped_term=158) if ordinary else dict(exact_term=185,mapped_term=108)
        if (stats['split_counts'] != dict(train=686,validation=128,test=456)
                or stats['training_groups'] != 683 or stats[field] != expected
                or stats['eligible_by_role'] != dict(train=648,validation=123,test=435)):
            raise ValueError('新版冻结划分或监督来源变化')
    elif (stats['split_counts'] != dict(train=688, validation=128, test=456)
            or stats['training_groups'] != 684 or stats['weak_training_types'] !=
            dict(exact_term=174, mapped_term=103) or stats['disease_candidates'] != 579):
        raise ValueError('CHD1282 冻结划分或监督来源变化，请复核版本')
    d['pairs'] = prompts(args.labels / 'feature_dictionary.xlsx', d['concepts'])
    return d


def population(d, path):
    if path is None:
        return []
    rows = read_table(path, ['disease_id', 'concept_id', 'low', 'high', 'evidence'])
    indices = [i for i, role in enumerate(d['split']) if role == 'train']
    b = d['batch']
    intervals = []
    seen = set()
    for row in rows:
        k = d['diseases'].index(row['disease_id'])
        j = d['concepts'].index(row['concept_id'])
        lo, hi = float(row['low']), float(row['high'])
        if not (j < 134 and 0 <= lo <= hi <= 1 and row['evidence'].strip()) or (j, k) in seen:
            raise ValueError('群体先验需要唯一病种与概念、审核依据及有效区间')
        seen.add((j, k))
        members = [n for n, i in enumerate(indices) if b['y'][i,k] and b['y_weight'][i,k]]
        if len({d['groups'][indices[n]] for n in members}) < 5:
            raise ValueError('审核病组有效患者不足五组')
        intervals.append((j, members, lo, hi))
        d['masks']['CC'][:, j] = d['masks']['CC'].any(1)
    return intervals


def image_rows(manifest, ids, author_digest=None):
    columns = ['scan_id','path','sx','sy','sz','offset','orientation_checked','sha256']
    if author_digest is not None:
        if digest(manifest) != author_digest:
            raise ValueError('作者间距清单与指定摘要不一致')
        columns += ['geometry_policy','scale_status','nx','ny','nz']
    rows = read_table(manifest, columns)
    by_id = {r['scan_id']: r for r in rows}
    if len(rows) != len(by_id) or set(by_id) != set(ids):
        raise ValueError('影像清单必须逐一覆盖纳入的扫描')
    result = []
    for i, key in enumerate(ids):
        r = by_id[key]
        spacing = tuple(float(r[k]) for k in ('sx','sy','sz'))
        if r['orientation_checked'] != 'yes' or not all(math.isfinite(x) and x > 0 for x in spacing):
            raise ValueError('需要已核方向与间距')
        if r['offset'] not in ('0','1024') or len(r['sha256']) != 64:
            raise ValueError('影像强度或摘要合同无效')
        entry = (i, Path(r['path']).resolve(strict=True), spacing, int(r['offset']), r['sha256'])
        if author_digest is not None:
            shape = tuple(int(r[k]) for k in ('nx','ny','nz'))
            if (r['geometry_policy'] != 'chd1282-author-ras-v1' or r['scale_status'] != 'author_spacing'
                    or min(shape) <= 0 or r['offset'] != '1024' or len(bytes.fromhex(r['sha256'])) != 32):
                raise ValueError('作者间距、数组尺寸或强度来源不符合 CHD1282 约定')
            entry += (shape,)
        result.append(entry)
    if len({r[1] for r in result}) != len(rows):
        raise ValueError('重复影像路径')
    return result


def read_cache(d, cache):
    info = json.loads((cache / 'index.json').read_text(encoding='utf8'))
    if info['axis'] != signature([d['ids'], d['concepts'], d['pairs']]):
        raise ValueError('编码顺序或提示词与当前标签不一致')
    def verified(name):
        path = cache / name
        if digest(path) != info['files'][name]:
            raise ValueError(f'缓存内容改变 {name}')
        return torch.load(path, map_location='cpu', weights_only=True)
    t = verified('text.pt')
    if t['identity'] != info['identity']:
        raise ValueError('图文缓存来源不一致')
    v = torch.stack([verified(f'{i}.pt') for i in range(len(d['ids']))])
    if v.shape != (len(d['ids']), t['text'].shape[-1]) or not torch.allclose(v.norm(dim=1), torch.ones(len(v)), atol=1e-4):
        raise ValueError('视觉编码维数或单位范数异常')
    d['batch']['v'] = v
    d['cache_id'] = signature(info)
    return t


def automatic(d, path, indices):
    names = d['statistics']['features']
    rows = read_table(path, ['scan_id','source','checkpoint_sha256','geometry_checked','held_out','status', *names])
    lookup = {r['scan_id']: r for r in rows}
    if len(rows) != len(lookup) or set(lookup) != {d['ids'][i] for i in indices}:
        raise ValueError('自动分割须覆盖每条测试扫描，失败也需登记')
    kept, failed = [], []
    b = d['batch']
    for i in indices:
        row = lookup[d['ids'][i]]
        if (row['source'] != 'automatic' or row['held_out'] != 'yes' or
                len(bytes.fromhex(row['checkpoint_sha256'])) != 32):
            raise ValueError('自动分割模型来源或独立性未核定')
        if row['status'] == 'failed':
            failed.append(d['ids'][i])
            continue
        if row['status'] != 'ok' or row['geometry_checked'] != 'yes':
            raise ValueError('缺少自动分割空间核对')
        mask = torch.tensor([bool(row[k].strip()) for k in names])
        if not mask.any():
            failed.append(d['ids'][i])
            continue
        values = torch.tensor([float(row[k]) if row[k].strip() else 0. for k in names])
        b['f'][i] = torch.where(mask, (values - d['mean']) / d['std'], 0.)
        b['f_mask'][i] = mask.float()
        kept.append(i)
    if not kept:
        raise ValueError('全部自动分割特征不可用')
    return kept, failed
