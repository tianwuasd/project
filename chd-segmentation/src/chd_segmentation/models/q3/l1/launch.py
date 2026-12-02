# 2026-12-02｜GPT-6｜代码助手2｜ImageCHD L1引用r2基座并按原检查点接续。
import argparse
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys


PROJECT = Path(__file__).resolve().parents[5]


def gpu_configuration(config,ids):
    if not ids or len(ids)>4 or len(set(ids))!=len(ids) or any(not v.strip() for v in ids):
        raise ValueError('显卡编号必须为1至4个不重复的编号或UUID')
    if config.get('q3',{}).get('route')!='Q3-A' or config.get('localizer',{}).get('mode')!='landmark_l1':
        raise ValueError('本入口仅支持Q3-A L1')
    result = deepcopy(config)
    result['device'] = 'cuda'
    result.setdefault('execution',{}).update(gpu_count=len(ids),min_gpus=len(ids),gpu_ids=ids,batch_layout=None)
    return result


def stages(run,world):
    selected = ['local'] if (run/'local/latest.pt').is_file() else ['localizer','local']
    for stage in selected:
        if (run/stage/'latest.pt').is_file():
            saved = json.loads((run/stage/'execution-topology.json').read_text(encoding='utf-8'))
            if saved['world']!=world:
                raise ValueError(f'{stage}已有检查点为{saved["world"]}个进程，请按原卡数续训；'
                                 f'本次请求{world}张显卡，已有文件保持不变')
    return selected


def main():
    parser = argparse.ArgumentParser(description='复用ImageCHD r2基座，接续L1定位器及A局部训练')
    parser.add_argument('--course',type=Path,required=True)
    parser.add_argument('--gpu-ids',default='0,1')
    args = parser.parse_args()
    course = args.course.resolve(strict=True)
    os.environ['CHD_RUNTIME_DIR'] = str(course)
    sys.path.insert(0,str(PROJECT))
    from code_runtime import pin,info,updater
    selected = pin(PROJECT)
    if selected!=PROJECT:
        os.execv(sys.executable,[sys.executable,'-u','-B',str(selected/'src/chd_segmentation/models/q3/l1/launch.py'),*sys.argv[1:]])
    print(json.dumps(dict(event='q3_a_launcher',**info(PROJECT)),ensure_ascii=False),flush=True)
    ids = [v.strip() for v in args.gpu_ids.split(',')]
    r2 = course/'configs/ImageCHD-Q-R2_fold0'
    base = (course/'runs/ImageCHD-Q-R2_fold0/base/best.pt').resolve(strict=True)
    prepared = (r2/'prepared.json').resolve(strict=True)
    config_path = course/'configs/ImageCHD-Q3-A-L1_fold0/l1.json'
    default_run = course/'runs/ImageCHD-Q3-A-L1_fold0'
    command = [sys.executable,'-u','-B',str(PROJECT/'run.py'),'models']
    if not config_path.exists():
        subprocess.run([*command,'configure-q3-l1','--r2-config',str(r2/'local.json'),
            '--prepared',str(prepared),'--base-checkpoint',str(base),'--run-dir',str(default_run),
            '--output',str(config_path)],check=True)
    config = json.loads(config_path.read_text(encoding='utf-8'))
    if Path(config['parents']['base']).resolve()!=base:
        raise ValueError('已有A配置的基座路径与指定r2基座不同，请核对原配置；已有文件保持不变')
    applied = gpu_configuration(config,ids)
    run = Path(applied['run_dir']).resolve()
    selected_stages = stages(run,len(ids))
    gpu_path = config_path.with_name('l1-gpus-'+str(len(ids))+'-'+sha256(','.join(ids).encode()).hexdigest()[:12]+'.json')
    if gpu_path.exists():
        if json.loads(gpu_path.read_text(encoding='utf-8'))!=applied:
            raise ValueError('派生显卡配置与本次请求不同，请另存或移除该派生配置后启动：'+str(gpu_path))
    else:
        updater(PROJECT).write_json(gpu_path,applied)
    for stage in selected_stages:
        resume = ['--resume'] if (run/stage/'latest.pt').is_file() else []
        subprocess.run([*command,'train','--config',str(gpu_path),'--prepared',str(prepared),
            '--stage',stage,'--device','cuda','--gpus',str(len(ids)),'--gpu-ids',','.join(ids),
            '--no-share-gpu','--wait-seconds','forever',*resume],check=True)
        if stage=='localizer' and not (run/'localizer/best.pt').is_file():
            raise FileNotFoundError('定位器阶段结束后缺少best.pt，停止启动局部模型')


if __name__=='__main__':
    main()
