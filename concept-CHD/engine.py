import json
import math
import os
import time
from pathlib import Path

import torch
from torch import nn

import losses
from classification import summarize
from cohort import automatic, population, read_cache, signature
from encoding_ct import digest
from model import ConceptModel


class Pipeline(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, v, f, f_mask, disease, regress=False):
        out = self.model.concepts(v, f, f_mask, regress=regress)
        if disease:
            out['q'] = self.model.disease(out['p'])
        return out


def predict_batch(forward, batch, experiment, disease, *, regress=False):
    # 2026-12-19 先心代码助手1-2：E2 的测量值只交给损失函数。
    f, mask = (batch['f'], batch['f_mask']) if experiment == 'E3' else (None, None)
    return forward(batch['v'], f, mask, disease, regress and not disease and experiment == 'E2')


def select(batch, indices):
    return {k: v[indices] for k, v in batch.items()}


def metrics(batch, scores, names, key):
    from sklearn.metrics import average_precision_score, roc_auc_score

    measured = {}
    mask = batch['m_mask' if key == 'm' else 'y_weight'] > 0
    for j, name in enumerate(names):
        valid = mask[:, j]
        labels = batch[key][valid, j].cpu().numpy()
        score = scores[valid, j].cpu().numpy()
        weights = batch['patient_weight'][valid].cpu().numpy()
        row = dict(positive=int(labels.sum()), negative=int(len(labels)-labels.sum()))
        if 0 < row['positive'] < len(labels):
            row.update(ap=float(average_precision_score(labels, score, sample_weight=weights)),
                       auc=float(roc_auc_score(labels, score, sample_weight=weights)))
        measured[name] = row
    return measured


def double_class(batch):
    known = batch['y_weight'] > 0
    return (known & (batch['y'] == 1)).any(0) & (known & (batch['y'] == 0)).any(0)


def save(path, payload):
    pending = path.with_suffix('.pending')
    with pending.open('wb') as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(pending, path)


def restore(path, model, identity, concepts_only=False):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state['identity'] != identity:
        raise ValueError('输入、源码、监督、特征或训练参数变化，请使用独立输出目录')
    if concepts_only:
        if state['phase'] != 1:
            raise ValueError('需先完成概念训练')
        current = model.state_dict()
        for key in current:
            if not key.startswith(('relations.CY.', 'relations.YY.', 'b_Y')):
                current[key] = state['model'][key]
        model.load_state_dict(current, strict=True)
    else:
        model.load_state_dict(state['model'], strict=True)
    return state


# 2026-12-20 先心代码助手1-2，三组按固定训练资格整组核算，保留原优化批次。
def supervised(args, d, relations, out, batch, disease, parts=None):
    if disease:
        return losses.stage2(relations, out['q'], batch, parts=parts)
    total = losses.stage1(relations, out, batch, weak_weight=d['statistics'].get('medical_positive_weight', .1),
                          keep=args.keep, parts=parts)
    if args.experiment == 'E2':
        aux = losses.auxiliary_loss(out['f_hat'], batch)
        if aux is not None:
            extra = args.aux_weight * aux
            total = extra if total is None else total + extra
            if parts is not None:
                parts['auxiliary'] = extra
    return total


@torch.no_grad()
def loss_report(args, d, relations, out, batch, disease):
    parts = {}
    total = supervised(args, d, relations, out, batch, disease, parts)
    if not disease and args.experiment=='E2' and 'auxiliary' not in parts:
        raise ValueError('整组缺少有效辅助回归目标')
    if total is None or not torch.isfinite(total):
        raise ValueError('整组无有效监督或损失非有限')
    return dict(total=float(total), **{k:float(v) if v is not None else None for k,v in parts.items()})


def fit(args, d, model, forward, directory, identity, phase, intervals, concept_id):
    disease = phase == 2
    if disease:
        restore(directory / 'concept-best.pt', model, concept_id, concepts_only=True)
        model.zero_grad(set_to_none=True)
        model.freeze_concepts()
    name = 'disease' if disease else 'concept'
    latest, best = (directory / f'{name}-{kind}.pt' for kind in ('latest', 'best'))
    train, val = [select(d['batch'], [i for i, s in enumerate(d['split']) if s == split])
                  for split in ('train','validation')]
    if disease:
        if not double_class(train).any():
            raise ValueError('疾病训练需要经审核的双类记录')
        train = select(train, train['y_weight'].any(1))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    generator = torch.Generator().manual_seed(args.seed + phase)
    start, stale, record, updates = 0, 0, math.inf, 0
    if latest.exists():
        if not args.resume:
            raise FileExistsError(latest)
        state = restore(latest, model, identity)
        if state['phase'] != phase:
            raise ValueError('检查点阶段错误')
        opt.load_state_dict(state['optimizer'])
        schedule.load_state_dict(state['schedule'])
        generator.set_state(state['generator'])
        start, stale, record, updates = (state[k] for k in ('epoch','stale','best','updates'))
        if state['is_best']:
            save(best, state)
        if not best.exists():
            raise FileNotFoundError(best)
    n = len(train['v'])
    use_groups = bool(intervals) and not disease
    for epoch in range(start+1, args.epochs+1):
        if stale >= args.patience:
            break
        if args.auto:
            from acceleration import wait_memory
            wait_memory(args.wait)
        t = time.monotonic()
        batches = [slice(None)] if use_groups else torch.randperm(n, generator=generator).split(args.batch)
        total, steps = 0., 0
        for idx in batches:
            b = select(train, idx)
            opt.zero_grad(set_to_none=True)
            out = predict_batch(forward, b, args.experiment, disease, regress=True)
            loss = supervised(args, d, model.relations, out, b, disease)
            if not disease:
                if use_groups:
                    group = losses.population_loss(out['p'], b['patient_weight'], intervals)
                    if group is not None:
                        loss = .1 * group if loss is None else loss + .1 * group
            if loss is None:
                continue
            if not torch.isfinite(loss):
                raise FloatingPointError('训练损失非有限')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
            opt.step()
            total += float(loss.detach())
            steps += 1
        if not steps:
            raise ValueError('训练没有有效监督')
        updates += steps
        schedule.step()
        model.eval()
        with torch.no_grad():
            out = predict_batch(forward, val, args.experiment, disease, regress=True)
            validation = loss_report(args, d, model.relations, out, val, disease)
            current = predict_batch(forward, train, args.experiment, disease, regress=True)
            training = loss_report(args, d, model.relations, current, train, disease)
        model.train()
        if disease:
            model.freeze_concepts()
        score = validation['total']
        improved = score < record
        stale = 0 if improved else stale+1
        if improved:
            record = score
        state = dict(identity=identity, phase=phase, epoch=epoch, stale=stale, updates=updates,
                     model=model.state_dict(), optimizer=opt.state_dict(), generator=generator.get_state(),
                     schedule=schedule.state_dict(), best=record, is_best=improved,
                     features=d['statistics']['features'], mean=d['mean'], std=d['std'])
        state.update(selection='min_validation_loss', train_terms=training, validation_terms=validation)
        if args.experiment == 'E2':
            state['auxiliary'] = d['auxiliary']
        save(latest, state)
        if improved:
            save(best, state)
        print(json.dumps(dict(phase=name, epoch=epoch, updates=updates, train_loss=training['total'],
                              validation_loss=score, update_batch_loss=total/steps, train_terms=training,
                              validation_terms=validation, selection=state['selection'],
                              best=record, elapsed=time.monotonic()-t,
                              c_mean=out['p'][:,:134].mean().item())), flush=True)


@torch.no_grad()
def evaluate(args, d, model, forward, identity, concept_id):
    concept = restore(args.output / 'concept-best.pt', model, concept_id, concepts_only=True)
    model.eval()
    rows = [i for i, role in enumerate(d['split']) if role == 'test']
    failed = []
    if args.experiment == 'E3':
        if not args.automatic:
            raise ValueError('正式 E3 测试只接受自动分割特征')
        rows, failed = automatic(d, args.automatic, rows)
    elif args.automatic:
        raise ValueError('E1、E2 只接受影像')
    b = select(d['batch'], rows)
    first = predict_batch(forward, b, args.experiment, False, regress=True)
    concept_loss = loss_report(args,d,model.relations,first,b,False)
    model.freeze_concepts()
    state = restore(args.output / 'disease-best.pt', model, identity)
    for phase, saved in enumerate((concept, state), 1):
        if (saved['phase']!=phase or not saved['is_best'] or saved['selection']!='min_validation_loss'
                or saved['best']!=saved['validation_terms']['total']):
            raise ValueError('需要两个阶段按验证损失保存的最佳检查点')
    for key, value in state['model'].items():
        if not key.startswith(('relations.CY.', 'relations.YY.', 'b_Y')) and not torch.equal(value, concept['model'][key]):
            raise ValueError('疾病检查点未沿用同一份冻结概念参数')
    out = predict_batch(forward, b, args.experiment, True)
    names = d['diseases']
    active = d['statistics']['eligible_diseases']
    cy, yy = model.relations['CY'](), model.relations['YY']()
    u = out['p'] @ cy + model.b_Y
    results = dict(identity=state['identity'], failed=failed, ids=[d['ids'][i] for i in rows],
                   concepts=d['concepts'], diseases=names, active=active,
                   automatic_sha256=digest(args.automatic) if args.automatic else None,
                   mathematical=metrics(b, out['p'][:,134:], d['concepts'][134:], 'm'),
                   record_agreement=metrics(b, out['q'], names, 'y'),
                   CY=cy.tolist(), YY=yy.tolist(), CC=model.relations['CC']().tolist(),
                   bias=model.b_Y.tolist(), initial_disease_logits=u.tolist(),
                   scores={names[j]:out['q'][:,j].sigmoid().tolist() for j in range(21) if names[j] in active},
                   **{k:out[k].tolist() for k in ('s','p','r','s0')})
    results['test_loss'] = {'concept':concept_loss, 'disease':loss_report(args,d,model.relations,out,b,True)}
    results['best_epochs'] = dict(concept=concept['epoch'], disease=state['epoch'])
    results['classification'] = {}
    for key, target, mask, axis, probabilities in (
            ('mathematical','m','m_mask',d['concepts'][134:],out['p'][:,134:]),
            ('record_agreement','y','y_weight',names,out['q'].sigmoid())):
        columns = {}
        for j, name in enumerate(axis):
            valid = b[mask][:,j] > 0
            columns[name] = zip(b[target][valid,j].tolist(), probabilities[valid,j].tolist())
        results['classification'][key] = summarize(columns)
    payload = json.dumps(results, allow_nan=False)
    with args.report.open('x', encoding='utf8') as f:
        f.write(payload)


def execute(args, d, devices):
    text = read_cache(d, args.cache)
    intervals = population(d, args.groups)
    recipe = {key:getattr(args, key) for key in
              ('experiment','seed','lr','epochs','batch','patience','keep')}
    e2 = args.experiment == 'E2'
    files = [args.run, None if e2 else args.features, args.groups, args.coverage if intervals else None]
    if 'supervision_table' in d['statistics']:
        files.append(args.labels / d['statistics']['supervision_table'])
    files += [args.labels / (key+'.csv') for key in ('cases','imaging_concepts','mathematical_concepts',
              'disease_labels','Q3_agent_02_CC','Q3_agent_02_CY','Q3_agent_02_YY')]
    if args.features and not e2:
        files.append(args.labels / 'auxiliary_features.csv')
    files += sorted(Path(__file__).parent.glob('*.py'))
    concept_id = signature([recipe, d['cache_id'], [digest(f) if f else None for f in files]])
    identity = signature([concept_id, digest(args.coverage) if args.coverage else None])
    if e2:
        supervised_rows = [i for i, role in enumerate(d['split']) if role in ('train','validation')]
        aux = dict(weight=args.aux_weight, columns=d['statistics']['features'],
                   whitelist=digest(args.features), targets=signature([
                       d['batch']['f'][supervised_rows].tolist(), d['batch']['f_mask'][supervised_rows].tolist(),
                       d['mean'].tolist(), d['std'].tolist()]))
        d['auxiliary'] = aux
        concept_id, identity = signature([concept_id, aux]), signature([identity, aux])
    torch.manual_seed(args.seed)
    count = len(d['mean'])
    model = ConceptModel(text['text'], text['temperature'], 0 if e2 else count,
                         d['priors'], d['masks'], auxiliary_count=count if e2 else 0).to(devices[0])
    net = Pipeline(model)
    if len(devices) > 1:
        net = nn.DataParallel(net, device_ids=[torch.device(k).index for k in devices])
    d['batch'] = {k:v.to(devices[0]) for k,v in d['batch'].items()}
    if args.command == 'evaluate':
        evaluate(args, d, model, net, identity, concept_id)
        return
    if args.phase != 'concept' and not d['statistics']['eligible_diseases']:
        raise ValueError('需补充疾病覆盖审核记录，概念训练可用 --phase concept')
    if not args.resume and args.phase != 'disease':
        args.output.mkdir(parents=True, exist_ok=False)
    elif not args.output.is_dir():
        raise FileNotFoundError(args.output)
    if args.resume and not (args.output / 'concept-latest.pt').exists():
        raise ValueError('恢复需要本轮完整检查点')
    if args.phase == 'both' and args.resume and (args.output / 'disease-latest.pt').is_file():
        fit(args, d, model, net, args.output, identity, 2, intervals, concept_id)
        return
    if args.phase != 'disease':
        fit(args, d, model, net, args.output, concept_id, 1, intervals, concept_id)
    if args.phase != 'concept':
        fit(args, d, model, net, args.output, identity, 2, intervals, concept_id)
