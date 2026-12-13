# 2026-12-13｜先心代码助手2-2｜正式评价拒绝两例诊断预测。
from pathlib import Path
from time import perf_counter

import numpy as np

from ..artifacts.store import digest, read_json, require_result_output, write_json
from ..observability.events import event, logged, stage
from .evaluation_blocks import count_labels


def case_data_identity(prepared, row, *, include_generation=False):
    plan = prepared['plan'] if include_generation else {
        key:value for key,value in prepared['plan'].items() if key!='generation'}
    return digest({"dataset": prepared["dataset"], "labels": prepared["dataset_json"]["labels"],
                   "image_sha256": (row.get('sha256') or {}).get('image', row.get('image')), "spacing_xyz": row["spacing_xyz"],
                   "geometry_policy": row["geometry_policy"], "unknown_classes": row["unknown_classes"],
                   "ignore_label_ids": row.get("ignore_label_ids", []), "plan": plan,
                   "technical": prepared["technical"]})


def evaluation_output(config, prepared, prediction_dir, output):
    protected = [prepared["manifest"]["data_root"], prediction_dir, config["run_dir"],
                 config["manifest"], config["plan"], config["pretrained"]]
    result = require_result_output(config, output, protected)
    if result.suffix.lower() != ".json":
        raise ValueError("评价输出必须是结果目录内的独立 JSON 文件")
    return result


def evaluation_settings(directory,has_predictions):
    run = Path(directory)/'prediction-run.json'
    if not run.is_file() and not has_predictions:
        return None
    settings = read_json(run)['task']['inference_settings']['q3']
    if settings['route']!='Q3-A' or settings['rules_version']!='Q3-20261120':
        raise ValueError('评价运行路线或版本不符')
    return settings


def evaluation_route(directory,requested):
    run = Path(directory)/'prediction-run.json'
    if run.is_file():
        import ijson
        with run.open('rb') as stream:
            route = next(ijson.items(stream,'task.inference_settings.q3.route'),None)
        if route is not None and route!='Q3-A':
            raise ValueError('已登记预测属于其他解剖路线')
        if requested and route is None:
            raise ValueError('当前运行未登记解剖评价路线')
        return route
    return 'Q3-A' if requested else None


@logged("evaluation", config_argument=3)
def evaluate(prediction_dir, prepared, output, config, *, q3_reference=None,q3_cases=None,surface_reference=None):
    q3 = evaluation_route(prediction_dir,'q3' in config or any(v is not None for v in (q3_reference,q3_cases,surface_reference)))
    args = (prediction_dir,prepared,output,config,q3_reference,q3_cases,surface_reference)
    if not q3:
        return evaluate_records(*args,None,0)
    from ..models.q3.evaluation_budget import evaluation_session,evaluation_capacity
    with evaluation_session(config,output) as guard:
        receipt = Path(prediction_dir)/'predictions.json'
        run = Path(prediction_dir)/'prediction-run.json'
        metadata = sum(p.stat().st_size*64 for p in (receipt,run) if p.is_file())
        budget = min(config.get('q3',{}).get('case_evidence_mib',128)*2**20,evaluation_capacity(guard)//3)
        if budget<4*2**20 or budget*2+metadata>evaluation_capacity(guard):
            raise MemoryError('评价收据、队列与病例解析空间超过当前资源容量')
        with guard.admit(2*budget+metadata,label='q3_reference_cases_matching_publication',wait=True) as ticket:
            if ticket is None:
                raise InterruptedError('解剖评价已取消')
            from ..artifacts.store import operation_lock
            result = evaluation_output(config,prepared,prediction_dir,output)
            with operation_lock(result.parent):
                return evaluate_records(*args,guard,budget)


def evaluate_records(prediction_dir,prepared,output,config,q3_reference,q3_cases,surface_reference,guard,budget):
    started = perf_counter()
    output = evaluation_output(config, prepared, prediction_dir, output)
    directory = Path(prediction_dir)
    q3 = guard is not None
    receipt_file = directory/'predictions.json'
    records = read_json(receipt_file)['cases'] if receipt_file.exists() or not q3 else {}
    if any(row.get('q3_check') is not None or row.get('scope')=='q3_diagnostic' for row in records.values()):
        raise ValueError('正式评价入口拒绝Q3两例诊断预测')
    rows = prepared['manifest']['cases']
    cohort = None
    if q3:
        from ..models.q3.dataset import case_rows
        from .q3_statistics import evaluation_cohort
        rows,cohort = evaluation_cohort(list(case_rows(prepared).values()),q3_cases,prepared['scope'])
    selection = [(row, records[row["case_id"]]) for row in rows if row["case_id"] in records]
    if not selection and not q3:
        raise ValueError("没有与当前评价清单匹配的预测")
    evidence_rows = {}
    evidence_keys = {r['case_id']:v['q3_evidence_file'] for r,v in selection if 'q3_evidence_file' in v}
    if q3 and len(evidence_keys)!=len(selection):
        raise ValueError('独立解剖参考需要每条预测都有方案A的证据记录')
    if q3 or evidence_keys:
        from ..models.q3.evaluation_budget import evaluate_bounded
        from ..artifacts.store import file_digest
        from .commit import CaseCommit
        paths = CaseCommit(prediction_dir,'evaluation')
        settings = evaluation_settings(directory,bool(selection))
        if guard is None:
            raise ValueError('解剖预测需要对应路线的评价配置')
        reference_digest = file_digest(q3_reference,boundary=guard.checkpoint) if q3_reference else None
        evidence_rows = evaluate_bounded(q3_reference,rows,records,paths,settings,evidence_keys,guard,budget,'Q3-A','q3-a-mm-3')
        if q3_reference and file_digest(q3_reference,boundary=guard.checkpoint)!=reference_digest:
            raise ValueError('评价期间独立参考发生变化')
    for index, (row, receipt) in enumerate(selection, 1):
        if receipt["data_identity"] not in (case_data_identity(prepared, row),
                case_data_identity(prepared, row, include_generation=True)):
            raise ValueError("预测与评价的数据、类别或标签版本不同")
    from .evaluation_geometry import evaluation_source_bindings, verify_evaluation_source_bindings
    source_bindings = evaluation_source_bindings(prepared,config,selection,
        boundary=guard.checkpoint if guard is not None else None)
    for row,receipt in selection:
        expected = (row.get('sha256') or {}).get('label')
        if expected is None and row['case_id'] in source_bindings:
            expected = source_bindings[row['case_id']]['sha256']['label']
        if receipt.get('reference_sha256') not in (None,expected):
            raise ValueError('预测与评价的标签内容版本不同')
    identity = digest({"cases": [{"data": receipt['data_identity'], "label": row.get('label'),
                                 "prediction": receipt.get('identity', receipt['file']),
                                 "checkpoint": receipt.get('checkpoint', receipt.get('checkpoint_file',receipt.get('checkpoint_sha256')))}
                                for row, receipt in selection], "metric": "supervised-dice-v2"})
    if source_bindings:
        identity = digest([identity,'legacy-path-source-audit-v1',{
            name:{key:value for key,value in proof.items() if key != 'source_stamp'}
            for name,proof in source_bindings.items()}])
    if q3 or evidence_keys:
        from .q3_statistics import surface_registry
        surfaces = surface_registry(surface_reference,prepared['dataset_json']['labels'])
        schema = 'q3-a-independent-endpoints-v6'
        identity = digest([identity,schema,evidence_keys,reference_digest,cohort,surfaces])
    if output.exists():
        if guard is not None and output.stat().st_size*64>budget:
            raise MemoryError('已有评价读取超过本次内存额度')
        previous = read_json(output)
        if previous.get("identity") != identity:
            raise FileExistsError("已有评价的输入或模型不同，请使用新的结果目录")
        improved = False
        if q3:
            for name,prior in previous['q3'].items():
                prior_limited = prior.get('prediction_status','').endswith('_memory_limit')
                current_limited = evidence_rows[name].get('prediction_status','').endswith('_memory_limit')
                if prior_limited and not current_limited:
                    improved = True
                elif not prior_limited and current_limited:
                    evidence_rows[name] = prior
        if not improved:
            verify_evaluation_source_bindings(source_bindings,boundary=guard.checkpoint if guard is not None else None)
            event(config["run_dir"], "evaluation_reused", cases=len(selection), output=str(output),seconds=perf_counter()-started)
            return {**previous, "reused": True}
    results = []
    classes = len(prepared["dataset_json"]["labels"])
    for row in rows:
        receipt = records.get(row["case_id"])
        if receipt is None:
            continue
        mark = perf_counter()
        event(config["run_dir"], "evaluation_case_started", case_id=row["case_id"],
              completed=len(results), total=len(selection))
        path = Path(prediction_dir) / receipt.get('baseline_file',receipt["file"])
        roi = tuple(slice(begin, end) for begin, end in receipt["roi_xyz"])
        surface = dict(surface_mm=surfaces,spacing=row['spacing_xyz'],guard=guard) if row['case_id'] in evidence_keys else {}
        by_class = count_labels(path,row['label'],roi,classes,row['unknown_classes'],
                               row.get('ignore_label_ids',[]),config,source=row,
                               export_space=receipt.get('export_space','source'),
                               source_binding=source_bindings.get(row['case_id']),**surface) if row.get('label') else {}
        results.append({"case_id": row["case_id"], "scope": receipt["scope"], "roi_xyz": receipt["roi_xyz"], "classes": by_class})
        if 'baseline_file' in receipt and row.get('label'):
            results[-1]['mechanism_classes'] = count_labels(paths.path(receipt['file']),row['label'],roi,classes,
                row['unknown_classes'],row.get('ignore_label_ids',[]),config,source=row,
                export_space=receipt.get('export_space','source'),
                source_binding=source_bindings.get(row['case_id']),**surface)
        event(config["run_dir"], "evaluation_case_completed", case_id=row["case_id"], completed=len(results),
              total=len(selection), seconds=perf_counter() - mark, supervised_classes=list(by_class),
              skipped_unknown_classes=row["unknown_classes"])
    aggregates = {}
    for c in range(1, classes):
        values = [row["classes"][str(c)]["dice"] for row in results
                  if str(c) in row["classes"] and row["classes"][str(c)]["dice"] is not None]
        aggregates[str(c)] = {"cases": len(values), "mean_dice": float(np.mean(values)) if values else None}
    summary = {"identity": identity, "scope": prepared["scope"], "labels": prepared["dataset_json"]["labels"],
               "cases": results, "aggregate": aggregates,
               "reused": False, "interpretation": "技术子区域运行结果，不证明泛化效果" if prepared["scope"] == "technical" else "按有监督类别评价"}
    if source_bindings:
        summary['source_provenance'] = source_bindings
    if q3 or evidence_keys:
        from ..models.q3.evidence import patient_summary
        from .q3_statistics import paired_and_safety
        summary.update(identity=identity,q3_metric_schema=schema,q3=evidence_rows,q3_evaluation_cohort=cohort,
            q3_anomalous_branch=patient_summary(evidence_rows,rows,20261120),
            q3_patient_comparisons=paired_and_safety(evidence_rows,rows))
    verify_evaluation_source_bindings(source_bindings,boundary=guard.checkpoint if guard is not None else None)
    write_json(output, summary)
    event(config["run_dir"], "evaluation_completed", cases=len(results), aggregate=aggregates,
          seconds=perf_counter() - started, output=str(output))
    return summary
