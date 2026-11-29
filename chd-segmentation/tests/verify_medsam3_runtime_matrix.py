from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil
import torch
import yaml

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))

from chd_segmentation.artifacts.store import digest,read_json,write_json
from chd_segmentation.models.medsam3.checkpoints import metadata,checkpoint_path
from chd_segmentation.models.medsam3.finetune import settings,check
from chd_segmentation.models.medsam3.resume import scientific_contract,resume_identity,content_contract
from chd_segmentation.training.checkpoint import tensors_equal


def run_matrix(root,project,base,training,val_case,deadline,report,budget,continue_only=False):
    def events(directory):
        path = directory/'events.jsonl'
        return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()] if path.is_file() else []

    def run(name,arguments,interrupt=False):
        began = time.monotonic()
        stopped = False
        with (root/(name+'.log')).open('w',encoding='utf-8') as output:
            process = subprocess.Popen([sys.executable,'-B',str(project/'run.py'),'models','medsam3',
                *arguments],stdout=output,stderr=subprocess.STDOUT)
            members = {process.pid}
            try:
                sampled = 0.
                while process.poll() is None:
                    now = time.monotonic()
                    if now-sampled >= 1:
                        rows = [p.info for p in psutil.process_iter(['pid','ppid','memory_info'])]
                        for _ in range(len(rows)):
                            added = {row['pid'] for row in rows if row['ppid'] in members}-members
                            if not added:
                                break
                            members.update(added)
                        rss = sum(row['memory_info'].rss for row in rows
                            if row['pid'] in members and row['memory_info'] is not None)
                        report['peak_group_rss_bytes'] = max(report['peak_group_rss_bytes'],rss)
                        if rss > 16*2**30:
                            raise MemoryError('测试进程组超过16GiB')
                        budget()
                        used = subprocess.check_output(['nvidia-smi','--query-gpu=memory.used',
                            '--format=csv,noheader,nounits'],text=True,timeout=10)
                        report['sampled_gpu_used_bytes'] = max(report['sampled_gpu_used_bytes'],
                            max(int(line)*2**20 for line in used.splitlines()))
                        sampled = now
                    pointer = root/'work/split/latest.json'
                    progress = read_json(pointer) if interrupt and pointer.is_file() else {}
                    if interrupt and progress.get('step') == 2 and progress.get('validation_pending'):
                        subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],check=True,
                            stdout=subprocess.DEVNULL,stderr=subprocess.STDOUT)
                        process.wait(timeout=15)
                        stopped = True
                        break
                    time.sleep(.05 if interrupt else .5)
                if interrupt != stopped or (not stopped and process.returncode):
                    raise RuntimeError(name+'未通过，见对应日志')
            finally:
                if process.poll() is None:
                    subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],check=True,
                        stdout=subprocess.DEVNULL,stderr=subprocess.STDOUT)
                    process.wait(timeout=15)
                processes = [p for p in psutil.process_iter() if p.pid in members]
                _,remaining = psutil.wait_procs(processes,timeout=10)
                alive = [p.pid for p in remaining]
                if alive:
                    raise RuntimeError('测试子进程尚未退出：'+str(alive))
                report['stages'].append(dict(name=name,seconds=time.monotonic()-began,
                    exit_code=process.returncode,deliberately_interrupted=stopped))
                write_json(root/'report.json',report)

    limit = ['--deadline',str(deadline)]
    configs = {}
    for name in ('control','split'):
        value = dict(training,run_dir=str(root/'work'/name))
        path = root/(name+'.yaml')
        path.write_text(yaml.safe_dump(value),encoding='utf-8')
        configs[name] = path
    config = settings(configs['split'])
    checked = check(config)
    began = time.monotonic()
    contract = scientific_contract(config,checked)
    report['compact_contract'] = dict(seconds=time.monotonic()-began,bytes=len(json.dumps(contract)),
        cases={role:len(items) for role,items in contract['sources'].items()},
        slices={role:sum(len(item['slices']) for item in items) for role,items in contract['sources'].items()},
        original_rows_preserved=all('source_stamp' in item['row'] for items in checked['sources'].values() for item in items))
    assert report['compact_contract']['original_rows_preserved']
    if not continue_only:
        run('control_two',['train','--config',str(configs['control']),'--stop-after','2',*limit])
        report['completed_updates'] = 2
        run('split_first',['train','--config',str(configs['split']),'--stop-after','1',*limit])
        report['completed_updates'] = 3
        run('split_second_pending',['train','--config',str(configs['split']),'--resume','--stop-after','1',*limit],True)
    split = root/'work/split'
    saved = torch.load(checkpoint_path(split/'latest.pt'),map_location='cpu',weights_only=True)
    assert saved['step'] == 2 and saved['validation_pending']
    report['completed_updates'] = 4
    pending = {key:saved[key] for key in ('lora','optimizer','scheduler','rank_rng')}
    del saved
    before = events(split)
    run('pending_resume_zero_updates',['train','--config',str(configs['split']),'--resume','--stop-after','1',*limit])
    final = torch.load(checkpoint_path(split/'latest.pt'),map_location='cpu',weights_only=True)
    assert final['step'] == 2 and not final['validation_pending']
    assert tensors_equal(pending['lora'],final['lora']) and tensors_equal(pending['optimizer'],final['optimizer'])
    after = events(split)[len(before):]
    assert sum(row['event'] in ('medsam3_lora_update','medsam3_lora_update_window') for row in after) == 0
    assert sum(row['event'] == 'medsam3_lora_validation' for row in after) == 1
    control = torch.load(checkpoint_path(root/'work/control/latest.pt'),map_location='cpu',weights_only=True)
    comparison = {key:tensors_equal(control[key],final[key]) for key in
        ('lora','optimizer','scheduler','rank_rng','step','best_loss','validation_pending')}
    report['continuous_vs_resumed'] = comparison
    report['pending_validation'] = dict(interrupted_step=2,resumed_updates=0,validation_passes=1,
        unchanged_lora_optimizer=True)
    identity,verified = resume_identity(metadata(split/'latest.pt'),config,checked,contract,split/'resume-proof.v1.json')
    assert identity == final['identity'] and verified['kind'] == 'contract'
    for key in ('precision','batch','learning_rate','source'):
        result = subprocess.run([sys.executable,'-B',__file__,'--reject',key,'--config',str(configs['split'])],
            capture_output=True,text=True,encoding='utf-8',timeout=60)
        (root/('reject-'+key+'.log')).write_text(result.stdout+result.stderr,encoding='utf-8')
        assert result.returncode != 0 and 'ValueError' in result.stderr and '未拒绝' not in result.stderr
    report['rejected_contract_changes'] = ['precision','batch','learning_rate','source']
    legacy = content_contract(config,checked)
    legacy_record = dict(identity=digest(legacy),contract=legacy,contract_identity=digest(legacy))
    identity,migration = resume_identity(legacy_record,config,checked,contract,split/'resume-proof.v1.json')
    assert identity == legacy_record['identity'] and migration['kind'] == 'content_contract_verified'
    report['schema2_contract_migration'] = '真实输入内容核验通过；未运行旧版模型状态恢复'
    report['worker_checkpoint_loads'] = [row['step'] for row in events(split) if row['event']=='medsam3_checkpoint_loaded']
    assert 1 in report['worker_checkpoint_loads'] and 2 in report['worker_checkpoint_loads']
    report['resource_pause_reloads'] = sum(row['event']=='medsam3_lora_waiting' for row in events(split))
    del control,final,pending
    base = deepcopy(base)
    base['lora_weights'] = str(split/'best_lora_weights.pt')
    base['slices'][val_case] = base['slices'][val_case][:1]
    path = root/'prediction.yaml'
    path.write_text(yaml.safe_dump(base,allow_unicode=True),encoding='utf-8')
    prediction = root/'work/prediction'
    run('prediction_one_slice',['predict','--config',str(path),'--case',val_case,'--output',str(prediction)])
    report.update(state='passed',prediction=read_json(prediction/'summary.json'))
    assert all(comparison.values()),comparison


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--config')
    parser.add_argument('--reject')
    parser.add_argument('--continue-root')
    parser.add_argument('--deadline',type=float)
    args = parser.parse_args()
    if args.continue_root:
        root = Path(args.continue_root).resolve(strict=True)
        if not time.time() < args.deadline <= time.time()+1800:
            raise ValueError('继续检查需要原固定截止')
        report = read_json(root/'report.json')
        write_json(root/'first-attempt.json',report)
        report.update(state='running',previous_failure=report.pop('failure',None))
        base = yaml.safe_load((root/'base.yaml').read_text(encoding='utf-8'))
        training = yaml.safe_load((root/'training.yaml').read_text(encoding='utf-8'))
        began = time.monotonic()
        previous_seconds = report['seconds']
        def budget():
            paths = list(root.rglob('*'))
            if any(path.is_symlink() for path in paths):
                raise ValueError('测试目录不能包含链接')
            files = [path for path in paths if path.is_file()]
            size = sum(path.stat().st_size for path in files)
            report['peak_artifact_files'] = max(report['peak_artifact_files'],len(files))
            report['peak_artifact_bytes'] = max(report['peak_artifact_bytes'],size)
            if time.time() >= args.deadline or size > 4*2**30 or len(files)>800:
                raise RuntimeError('达到批准测试范围上限')
        for key,name in dict(TMP='temporary',TEMP='temporary',TMPDIR='temporary',
            MPLCONFIGDIR='matplotlib',TRITON_CACHE_DIR='triton',CUDA_CACHE_PATH='cuda').items():
            os.environ[key] = str(root/name)
        try:
            run_matrix(root,Path(__file__).resolve().parents[1],base,training,training['val_cases'][0],
                args.deadline,report,budget,continue_only=True)
        finally:
            if sys.exc_info()[1] is not None:
                report.update(state='failed',failure=str(sys.exc_info()[1]))
            report['seconds'] = previous_seconds+time.monotonic()-began
            write_json(root/'report.json',report)
        sys.exit(0)
    config = settings(args.config)
    checked = check(config)
    current = scientific_contract(config,checked)
    if args.reject == 'precision':
        current['science']['precision'] = 'fp32'
    elif args.reject == 'source':
        current['sources']['train'][0]['classes'] = [6]
    else:
        current['training'][args.reject] = 2 if args.reject == 'batch' else .001
    directory = Path(config['training']['run_dir'])
    resume_identity(metadata(directory/'latest.pt'),config,checked,current,directory/'resume-proof.v1.json')
    raise AssertionError('不兼容科学合同未拒绝')
