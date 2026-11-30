# 2026-11-30｜GPT-6｜代码助手2｜引用既有ImageCHD r2输入及基座生成独立L1配置。
from copy import deepcopy
from pathlib import Path
import json

import yaml

from ...workflow import options,validated_q_groups
from ....preprocessing.prepare import load_prepared
from ..dataset import native_labels


def configure(r2_config,prepared_file,base_checkpoint,run_dir,output):
    base = Path(base_checkpoint).resolve(strict=True)
    prepared_path = Path(prepared_file).resolve(strict=True)
    saved = options(r2_config)
    prepared = load_prepared(prepared_path)
    if saved['model']!='q_route1' or 'q3' in saved or prepared['dataset']!='imagechd' or saved['technical']:
        raise ValueError('接入需要正式ImageCHD Q-r2配置与离线输入')
    native_labels(prepared)
    validated_q_groups(saved,prepared)
    destination = Path(output).resolve()
    run = Path(run_dir).resolve()
    if run==Path(saved['run_dir']).resolve() or run in base.parents or base.is_relative_to(run):
        raise ValueError('L1运行目录须与旧r2基座及其任务目录分开')
    if destination.exists():
        raise FileExistsError('L1配置已经存在，保留当前实验配方：'+str(destination))
    template = Path(__file__).resolve().parents[5]/'configs/models/q3_a_l1.yaml'
    config = deepcopy(yaml.safe_load(template.read_text(encoding='utf-8')))
    for key in ('precision','seed','groups','accumulation','execution','input_source','dependency_root',
                'training_cache','cpu_preparation','logging','threads'):
        config[key] = deepcopy(saved[key])
    config.update(run_dir=str(run),work_root=saved['work_root'] or str(run.parent),pretrained=None,
        parents=dict(base=str(base),localizer=str(run/'localizer/best.pt')))
    config['localizer']['enabled_tasks'] = [0,1,4]
    config['q3']['parent_source'] = 'external'
    destination.parent.mkdir(parents=True,exist_ok=True)
    with destination.open('x',encoding='utf-8') as stream:
        json.dump(config,stream,ensure_ascii=False,indent=2,allow_nan=False)
    return dict(config=str(destination),prepared=str(prepared_path),base=str(base),run_dir=str(run),
                base_verified='局部训练启动时检查权重内部阶段、类别、冻结组别、来源及最佳选模状态')
