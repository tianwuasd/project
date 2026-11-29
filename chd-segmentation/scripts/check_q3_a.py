import ast
import os
from pathlib import Path
import sys
import argparse
import json


def no_writes(event,args):
    if event=='open' and args[2] & (os.O_CREAT|os.O_TRUNC|os.O_WRONLY|os.O_RDWR|os.O_APPEND):
        raise PermissionError('检查禁止写入：'+str(args[0]))
    if event=='os.mkdir' and Path(args[0]).is_dir():
        return
    if event in {'os.mkdir','os.rename','os.remove','os.rmdir','os.link','os.symlink','os.truncate',
                 'os.chmod','socket.connect','subprocess.Popen'}:
        raise PermissionError('检查禁止副作用：'+event)


def main():
    if not sys.dont_write_bytecode:
        raise ValueError('请以 python -B 执行检查')
    os.environ.update(nnUNet_n_proc_DA='1',NUMBA_DISABLE_JIT='1',MPLBACKEND='Agg')
    sys.addaudithook(no_writes)
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(root/'src'))
    files = sorted((root/'src').rglob('*.py'))+[Path(__file__)]
    for path in files:
        ast.parse(path.read_text(encoding='utf-8-sig'),filename=str(path))
    print(f'AST: {len(files)}',flush=True)
    import yaml
    config_path = root/'configs/models/q3_a.yaml'
    with config_path.open(encoding='utf-8') as stream:
        raw = yaml.safe_load(stream)
    assert raw['q3']['route']=='Q3-A' and raw['q3']['parent_source']=='route'
    print('YAML: Q3-A',flush=True)
    from chd_segmentation.models.workflow import options
    from chd_segmentation.models.q3.adapter import DenseAdapter
    from chd_segmentation.models.q3.dense import DenseModel
    from chd_segmentation.models.q3.anatomy import FIELDS,SUPPORT_KEYS
    from chd_segmentation.models.q3.space import source_affine_mm
    from chd_segmentation.models.q3.lesions import read_lesions
    from chd_segmentation.models.q3.receivers import receiver_contains,MAX_TILES,TILE
    from chd_segmentation.models.q3.resources import admit_case
    from chd_segmentation.models.q3.experiment import resolve_correction,native_difference
    from chd_segmentation.models.q3.endpoints import primary_endpoint
    from chd_segmentation.models.q3.endpoints import branch_readout
    from chd_segmentation.models.q3.evidence import (
        ambiguous_outlets,assign_outlets,evaluate_evidence,minimum_cost_pairs,outlet_readout,patient_summary)
    from chd_segmentation.models.q3.lesions import best_compatible
    from chd_segmentation.models.q3.resources import active_resources,wait_device
    from chd_segmentation.models.q3.stitch import stitch
    from chd_segmentation.prediction.metrics import evaluate
    from chd_segmentation.training.stopping import resolve_budget
    config = options(config_path)
    assert config['q3']['route']=='Q3-A' and set(config['parents'])=={'base','localizer'}
    budgets = {stage:resolve_budget(config,config['model'],stage)['updates'] for stage in ('base','localizer','local')}
    print('modules:',DenseAdapter.__name__,DenseModel.__name__,evaluate.__name__,'stage budgets:',budgets)
    print('anatomical fields:',len(FIELDS),'interfaces:',*(func.__name__ for func in
          (resolve_correction,native_difference,primary_endpoint,stitch)))
    assert len(SUPPORT_KEYS)==4*len(FIELDS)==len(set(SUPPORT_KEYS))
    print('independent instance/plane fields:',len(SUPPORT_KEYS),'receiver blocks:',MAX_TILES,'tile edge:',TILE)
    print('interfaces:',*(func.__name__ for func in (read_lesions,source_affine_mm,receiver_contains,admit_case)))
    import inspect
    def named_calls(fn):
        return [x.func.id for x in ast.walk(ast.parse(inspect.getsource(fn))) if
                isinstance(x,ast.Call) and isinstance(x.func,ast.Name)]
    for fn,expected in ((primary_endpoint,branch_readout),(patient_summary,branch_readout),
            (read_lesions,best_compatible),(admit_case,active_resources),(active_resources,wait_device)):
        assert expected.__name__ in named_calls(fn),(fn.__name__,expected.__name__)
    print('endpoint and admission interfaces:',*(fn.__name__ for fn in
          (branch_readout,patient_summary,outlet_readout,best_compatible,active_resources,wait_device)))
    case_calls = named_calls(evaluate_evidence)
    assert case_calls.count(assign_outlets.__name__)==1 and case_calls.count(outlet_readout.__name__)==2
    assignment_calls = named_calls(assign_outlets)
    assert assignment_calls.count(minimum_cost_pairs.__name__)==1 and assignment_calls.count(ambiguous_outlets.__name__)==1
    readout_calls = named_calls(outlet_readout)
    assert not {assign_outlets.__name__,minimum_cost_pairs.__name__,'matched_edges','linear_sum_assignment'}.intersection(readout_calls)
    print('case outlet interfaces: one assignment, two readouts, ambiguity records')
    from chd_segmentation.models.q3 import training_replay,evaluation_budget
    from chd_segmentation.prediction.q3_statistics import surface_registry,paired_and_safety
    from monai.metrics.utils import get_mask_edges
    assert {'spacing','crop','always_return_as_numpy'}<=inspect.signature(get_mask_edges).parameters.keys()
    assert 'training_fields' in inspect.getsource(training_replay.replay_fields)
    assert 'matching_bytes' in named_calls(evaluation_budget.evaluate_bounded)
    print('evaluation and replay:',surface_registry.__name__,paired_and_safety.__name__,get_mask_edges.__name__)
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest',type=Path)
    parser.add_argument('--groups',type=Path)
    parser.add_argument('--resource-report',type=Path)
    args = parser.parse_args()
    if args.resource_report:
        from chd_segmentation.acceleration.limits import reserve_margin
        report = json.loads(args.resource_report.read_text(encoding='utf-8-sig'))
        records = [json.loads(line) for line in report['stages'][-1]['log'].splitlines()
                   if line.startswith('{') and '"event": "waiting_resources"' in line]
        actual = records[-1]
        margin = config['execution'].get('memory_margin_fraction',.5)
        raw = round(actual['alternatives'][0]['minimum_bytes']/(1+margin))
        result = reserve_margin(raw,actual['memory_budget_bytes'],margin)
        assert result['admitted'] and raw<=result['memory_bytes']<=actual['memory_budget_bytes']
        assert result['memory_bytes']<=result['requested_memory_bytes']
        print('historical real admission:',raw,actual['memory_budget_bytes'],result,
              'scope: buffer arithmetic only; no model execution')
    if bool(args.manifest)!=bool(args.groups):
        parser.error('需同时提供实际冻结清单及分组文件')
    if args.manifest:
        from chd_segmentation.config import load_config
        from chd_segmentation.prediction.metrics import evaluation_route,evaluation_settings
        cli_config = load_config(root/'configs/experiments/chd1282_stunet.yaml')
        assert 'q3' not in cli_config and not (Path(cli_config['run_dir'])/'prediction-run.json').exists()
        assert evaluation_route(cli_config['run_dir'],True)==raw['q3']['route']
        assert evaluation_route(cli_config['run_dir'],False) is None
        assert evaluation_settings(cli_config['run_dir'],False) is None
        print('real CLI config and absent run metadata:',cli_config['dataset'],raw['q3']['route'])
        rows = {r['case_id']:r for r in json.loads(args.manifest.read_text(encoding='utf-8-sig'))['cases']}
        groups = json.loads(args.groups.read_text(encoding='utf-8-sig'))
        ids = [n for k in 'ABCD' for n in groups[k]]
        patients = {rows[n]['patient'] for n in ids}
        counts = [len(groups[k]) for k in 'ABCD']
        if len(set(ids))!=1174 or len(patients)!=1174 or counts!=[393,197,128,456]:
            raise ValueError('实际冻结病例计数不符')
        print('real manifest:',len(rows),'indexed patients:',len(patients),'groups:',counts,
              'unassigned:',len(rows.keys()-set(ids)),'registered patient affines:',
              sum(bool(rows[n].get('patient_geometry')) for n in ids))


if __name__=='__main__':
    main()
