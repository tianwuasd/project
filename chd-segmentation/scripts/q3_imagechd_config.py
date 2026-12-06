# 2026-12-04｜GPT-6｜代码助手2｜引用原ImageCHD冻结输入及已训练r2父模型的正式配置。
import argparse
from copy import deepcopy
from hashlib import sha256
import json
import math
import os
import re
from pathlib import Path
import subprocess
import sys


def paths(args):
    root, code = args.root.resolve(), args.code.resolve(strict=True)
    course = root/'course/chd-segmentation'
    name = args.run_name
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',name):
        raise ValueError('实验运行名称仅允许英文、数字、下划线、点与短横线')
    if numerical_options(args) and name=='ImageCHD-Q3-A-L1_fold0':
        raise ValueError('显式TF32或benchmark需要独立Q3_RUN_NAME，原实验保持原数值模式')
    run = course/'runs'/name
    tag = sha256(args.gpu_ids.encode()).hexdigest()[:12]
    directory = course/'configs'/name/('formal-'+tag)
    result = root/'result/chd-segmentation/imagechd/q3-a-l1/fold_0'/name
    return dict(root=root,code=code,course=course,run=run,directory=directory,result=result,
        r2=course/'configs/ImageCHD-Q-R2_fold0',
        base=course/'runs/ImageCHD-Q-R2_fold0/base/best.pt',
        origin=course/'configs'/name/'l1.json',
        config=directory/'l1.json',evaluation=directory/'evaluation.json',
        predictions=result/'predictions-D',metrics=result/'evaluations/D.json')


def numerical_options(args):
    return {key:value=='true' for key,value in (('tf32',args.tf32),('cudnn_benchmark',args.cudnn_benchmark))
            if value!='inherit'}


def activate(args,p):
    os.environ['CHD_RUNTIME_DIR'] = str(p['course'])
    sys.path.insert(0,str(p['code']))
    from code_runtime import pin,info
    code = pin(p['code'])
    source = info(code)
    if source['modified'] or source['sha'] != args.expected_sha:
        raise ValueError('实际固定代码与已审核的服务器部署SHA不同')
    sys.path.insert(0,str(code/'src'))
    return code,source


def inputs(p):
    from chd_segmentation.models.workflow import options,validated_q_groups
    from chd_segmentation.models.offline import validate_model_storage
    from chd_segmentation.preprocessing.prepare import load_prepared
    from chd_segmentation.datasets.splits import select_test
    from chd_segmentation.models.q3.dataset import native_labels
    saved = options(p['r2']/'local.json')
    prepared = load_prepared(p['r2']/'prepared.json')
    if saved['model']!='q_route1' or 'q3' in saved or saved['technical'] or (
        prepared['dataset'],prepared['scope'],prepared['fold'])!=('imagechd','formal',0) or prepared.get('partial'):
        raise ValueError('必须引用正式ImageCHD fold0原r2配置及完整原输入')
    if prepared['technical']['roi_xyz'] or len(native_labels(prepared))!=8:
        raise ValueError('原输入含技术ROI或类别不属于原生ImageCHD八类')
    groups = validated_q_groups(saved,prepared)
    sets = {role:{r['case_id'] for r in prepared['manifest']['cases'] if role in r['roles']}
            for role in ('train','validation','test')}
    if set(groups['A'])|set(groups['B'])!=sets['train'] or set(groups['C'])!=sets['validation'] or set(groups['D'])!=sets['test']:
        raise ValueError('原r2冻结组别与原训练/验证/测试成员不同')
    if {r['case_id'] for r in select_test(prepared['manifest'],'internal')['cases']}!=set(groups['D']):
        raise ValueError('ImageCHD内部测试与冻结D组不同')
    validate_model_storage(saved,prepared)
    return saved,prepared,groups


def write_config(path,value):
    from chd_segmentation.artifacts.store import read_json,write_json
    if path.exists():
        if read_json(path)!=value:
            raise FileExistsError('已有配置不同，保留原文件：'+str(path))
        return
    write_json(path,value)


def write_evaluation_config(path,value):
    # 2026-12-06｜GPT-6｜代码助手2：旧文件仅允许已核实的运行时标记差异。
    from chd_segmentation.artifacts.store import read_json,write_json
    from chd_segmentation.config import config_source,load_config_value
    source = config_source(value)
    load_config_value(source,path)
    if path.exists():
        previous = read_json(path)
        if config_source(previous)!=source:
            raise FileExistsError('已有评价配置的科学、路径或资源设置不同，保留原文件：'+str(path))
        if previous!=source:
            write_json(path,source)
        return
    write_json(path,source)


def configure(args,p,saved,prepared):
    from chd_segmentation.artifacts.store import read_json
    from chd_segmentation.models.q3.l1.configure import configure as configure_l1
    from chd_segmentation.models.q3.l1.launch import gpu_configuration
    from chd_segmentation.models.workflow import options
    from chd_segmentation.config import load_config,config_source,load_config_value
    if not p['origin'].exists():
        configure_l1(p['r2']/'local.json',p['r2']/'prepared.json',p['base'],p['run'],p['origin'])
    model = options(p['origin'])
    if model['technical'] or Path(model['run_dir']).resolve()!=p['run'] or (
        Path(model['parents']['base']).resolve()!=p['base'] or
        Path(model['parents']['localizer']).resolve()!=p['run']/'localizer/best.pt') or (
        model['localizer']['mode'],model['localizer']['enabled_tasks'],model['q3']['parent_source'])!=('landmark_l1',[0,1,4],'external'):
        raise ValueError('现有L1配置的正式范围/父模型/运行目录/配方不同，原件保留')
    model = gpu_configuration(model,args.gpu_ids.split(','))
    model.update(numerical_options(args))
    model['execution'].update(memory_policy='shared_host_95',ram_fraction=.95,
        max_wait=None,wait_seconds=None,host_max_wait=30,workers=0,share=False,
        validation_block_bytes=64*2**20,validation_max_block_bytes=None)
    model['cpu_preparation'] = dict(model['cpu_preparation'],enabled=True,block_bytes=2*2**30,max_block_bytes=4*2**30)
    model['prepared_cache'] = dict(model['prepared_cache'],enabled=True,cleanup_after_training=True)
    if model['precision']!=saved['precision']:
        raise ValueError('L1与已冻结r2精度不同')
    # 评价入口消费原STU冻结的公共资源配置；模型路线取自真实Q3预测收据。
    frozen = read_json(p['course']/'runs/ImageCHD-STUNet-20261115_fold0/run.json')
    if frozen['prepared']['identity']!=prepared['identity']:
        raise ValueError('原STU与r2冻结准备描述身份不同')
    evaluation = deepcopy(frozen['config'])
    evaluation.update(model='stunet',run_dir=str(p['run']/'evaluation'),work_root=str(p['course']),result_root=str(p['result']))
    evaluation['resources'].update(memory_policy='shared_host_95',ram_fraction=.95,device='cpu',
        gpu_count=1,gpu_ids=None,min_gpus=None,batch_layout=None,share=False,cpu_processes=1,
        validation_block_bytes=64*2**20,validation_max_block_bytes=None,
        workers=0,max_wait=30,wait_seconds=30,host_max_wait=30)
    load_config_value(config_source(evaluation),p['evaluation'])
    write_config(p['config'],model)
    write_evaluation_config(p['evaluation'],evaluation)
    options(p['config'])
    load_config(p['evaluation'])


def parent(p,prepared,groups,key,model):
    from chd_segmentation.models.workflow import load_state,validated_q_groups
    from chd_segmentation.models.q3.config import check_parent_source
    path = p['base'] if key=='base' else p['run']/'localizer/best.pt'
    if not path.is_file():
        raise FileNotFoundError('缺少已训练父模型：'+str(path))
    state = load_state(path)
    if state['stage']!=key or state['scope']!='formal' or state['prepared']['dataset']!='imagechd' or (
        state['config']['model']!='q_route1' or state['config']['technical'] or state['update']<1):
        raise ValueError('父文件并非本数据集已训练的正式阶段检查点')
    if state['prepared']['dataset_json']!=prepared['dataset_json'] or state['training_cases']!=groups['A'] or (
        validated_q_groups(state['config'],state['prepared'])!=groups):
        raise ValueError('父模型类别或冻结组别不同')
    if not state['history'] or not math.isfinite(state['best']) or state['history'][-1].get('validation_loss')!=state['best']:
        raise ValueError('父模型不是原C组选出的完整最佳检查点')
    check_parent_source(state['prepared'],prepared)
    if key=='localizer' and state['config'].get('localizer')!=model['localizer']:
        raise ValueError('定位器不是同一L1科学配方')
    result = dict(path=str(path),stage=key,update=state['update'],best=state['best'],
                  training_cases=len(state['training_cases']),native_classes=len(prepared['dataset_json']['labels']))
    del state
    return result


def main():
    parser = argparse.ArgumentParser(description='ImageCHD Q3-A/L1正式输入、配置与父模型检查；不训练模型')
    parser.add_argument('action',choices=('pin','configure','check','check-base','check-parents','evaluate'))
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--code',type=Path,required=True)
    parser.add_argument('--expected-sha',required=True)
    parser.add_argument('--gpu-ids',default='4,5')
    parser.add_argument('--run-name',default='ImageCHD-Q3-A-L1_fold0')
    parser.add_argument('--tf32',choices=('inherit','true','false'),default='inherit')
    parser.add_argument('--cudnn-benchmark',choices=('inherit','true','false'),default='inherit')
    args = parser.parse_args()
    p = paths(args)
    code,source = activate(args,p)
    if args.action=='pin':
        print(code)
        return
    # 直接导入本方案必需的真实接口；旧的不完整源码在准备前终止。
    from chd_segmentation.models.q3.adapter import DenseAdapter
    from chd_segmentation.models.q3.training_replay import read_patch
    from chd_segmentation.models.q3.l1.inputs import preparation_config
    from chd_segmentation.prediction.frozen_windows import window_options
    saved,prepared,groups = inputs(p)
    if args.action=='configure':
        configure(args,p,saved,prepared)
    from chd_segmentation.models.workflow import options
    from chd_segmentation.models.q3.l1.launch import stages
    from chd_segmentation.training.stopping import resolve_budget
    model = options(p['config'])
    if any(model.get(key)!=value for key,value in numerical_options(args).items()):
        raise ValueError('已有实验的显式数值模式不同，请使用独立运行名称及原配置接续')
    stages(p['run'],len(args.gpu_ids.split(',')))
    result = dict(source=source,prepared_identity=prepared['identity'],data=prepared['storage']['root'],
        groups={k:len(v) for k,v in groups.items()},config=str(p['config']),evaluation_config=str(p['evaluation']),
        statistics_fit_cases=len(prepared['plan'].get('fit_ids',[])),
        statistics_fit_subset_of_A=set(prepared['plan'].get('fit_ids',[]))<=set(groups['A']),
        statistics_fit_subset_of_AB=set(prepared['plan'].get('fit_ids',[]))<=(set(groups['A'])|set(groups['B'])),
        statistics_fit_disjoint_from_CD=not (set(prepared['plan'].get('fit_ids',[]))&(set(groups['C'])|set(groups['D']))),
        base=str(p['base']),localizer=str(p['run']/'localizer/best.pt'),
        localizer_exists=(p['run']/'localizer/best.pt').is_file(),run_dir=str(p['run']),
        budgets={s:resolve_budget(model,'q_route1',s) for s in ('localizer','local')})
    if args.action in ('check-base','check-parents'):
        result['base_verified'] = parent(p,prepared,groups,'base',model)
    if args.action=='check-parents':
        result['localizer_verified'] = parent(p,prepared,groups,'localizer',model)
    if args.action=='evaluate':
        command = [sys.executable,'-u','-B',str(code/'run.py'),'evaluate','--config',str(p['evaluation']),
            '--prepared',str(p['r2']/'prepared.json'),'--predictions',str(p['predictions']),'--output',str(p['metrics'])]
        for name in groups['D']:
            command.extend(('--q3-case',name))
        subprocess.run(command,check=True)
    print(json.dumps(result,ensure_ascii=False,allow_nan=False))


if __name__=='__main__':
    main()
