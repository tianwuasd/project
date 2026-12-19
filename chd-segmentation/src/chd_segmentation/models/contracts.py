# 2026-11-29｜GPT-6｜代码助手2｜可选L1身份进入恢复及预测合同。
from copy import deepcopy


RUNTIME_FIELDS = {'run_dir','threads','dependency_root','official_root','execution','work_root',
    'device','logging','checkpoint_dir','attempt_ledger','save_every_updates','save_every_seconds','distributed_backend',
    'training_cache','resume_budget','cpu_preparation','prepared_cache'}
INFERENCE_FIELDS = ('model','method','max_candidates','patch','local_size','frames','resolution','seed','gray_window')
NUMERICAL_FIELDS = ('precision','tf32','cudnn_benchmark')


def numerical_settings(config):
    return dict(precision=config.get('precision','fp32'),tf32=config.get('tf32'),
                cudnn_benchmark=config.get('cudnn_benchmark'))


def resume_contract(config,prepared,stage):
    from .workflow import stage_case_names,training_names
    names = stage_case_names(config,prepared,stage)
    settings = {key:value for key,value in config.items() if key not in RUNTIME_FIELDS|{'input_source'}}
    settings.update(numerical_settings(config))
    return dict(settings=settings,
        dataset=prepared['dataset'],dataset_json=prepared['dataset_json'],scope=prepared['scope'],
        training_names=training_names(config,prepared,stage),consumed_names=names,
        cases=[{key:row.get(key) for key in ('case_id','roles','patient','unknown_classes','ignore_label_ids')}
               for row in prepared['manifest']['cases'] if row['case_id'] in names])


def require_resume_contract(saved_config,saved_prepared,config,prepared,stage):
    previous = resume_contract(saved_config,saved_prepared,stage)
    current = resume_contract(config,prepared,stage)
    if config['model']=='q_route1':
        for value in (previous,current):
            if value['settings'].get('updates_per_epoch') is None:
                value['settings']['updates_per_epoch'] = 250
    if config.get('resume_local_1to4') and not saved_config.get('resume_local_1to4'):
        if (stage!='local' or saved_config['validate_every']!=1000 or config['validate_every']!=250
                or config.get('resume_budget')):
            raise ValueError('局部续训仅允许验证间隔从1000改为250')
        previous['settings'].update(resume_local_1to4=True,validate_every=250)
    if config['model']=='q_route1' and config.get('resume_budget',False):
        for value in (previous,current):
            for key in ('updates','epochs','updates_per_epoch','validate_every'):
                value['settings'].pop(key,None)
    if previous!=current:
        raise ValueError('恢复的科学设置、训练验证划分或类别监督语义不同')
    return (saved_prepared['storage']!=prepared['storage'] or saved_prepared['plan']!=prepared['plan']
        or saved_prepared['technical']!=prepared['technical']
        or saved_config['input_source']!=config['input_source'])


def inference_settings(config):
    keys = (*INFERENCE_FIELDS,'input_source') + (('q3',) if 'q3' in config else ())
    if 'localizer' in config:
        keys += ('localizer',)
    value = {key:deepcopy(config[key]) for key in keys}
    if 'q3' in config:
        value['numerical_policy'] = numerical_settings(config)
    return value


def frozen_inference_config(config,saved):
    # 预测组别由任务身份单独记录，同一固定权重支持四种写回策略。
    if config.get('q3',{}).get('local_mode')=='region_refinement':
        config = dict(config,q3=dict(config['q3'],refinement_arm='geometry'))
    if 'q3' in config and numerical_settings(config) != numerical_settings(saved):
        raise ValueError('预测数值策略与固定模型快照不同')
    if config.get('localizer')!=saved.get('localizer'):
        raise ValueError('预测定位器模式与固定模型快照不同')
    if config.get('q3')!=saved.get('q3'):
        raise ValueError('方案、规则或几何计算合同与检查点不一致')
    if any(config[key]!=saved[key] for key in INFERENCE_FIELDS):
        raise ValueError('预测科学设置与固定模型快照不同')
    value = deepcopy(saved)
    value.update({key:deepcopy(config[key]) for key in RUNTIME_FIELDS if key in config})
    value['input_source'] = deepcopy(config['input_source'])
    return value
