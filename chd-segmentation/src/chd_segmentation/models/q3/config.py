from pathlib import Path
import math
import yaml

from .space import LABELS, VESSELS


def configure(config,root):
    settings = config['q3']
    required = {'route','rules_version','labels','units','parent_source','targets','geometry_writeback',
        'center_cut','endpoint_cut','junction_cut','base_cut','object_cut','edge_cut','tau_mm','tail_tau',
        'min_arc_mm','corridor_mm','merge_arc_mm','match_mm','epsilon','voxel_tile','point_chunk',
        'max_segments','weights','reference_file','candidate_policy','candidate_stride','expansion_cut',
        'max_path_nodes','path_search_mm','image_center_cut','max_empty_batches',
        'merge_mm','merge_cos','ct_difference','field_cut','field_path_mm','local_mode'}
    settings.setdefault('case_evidence_mib',128)
    if settings.get('local_mode')=='region_refinement':
        required.add('refinement_scope')
        required.add('refinement_arm')
        if settings.setdefault('refinement_arm','geometry') not in ('base','direct','intensity','geometry'):
            raise ValueError('纠错预测对照组无效')
        if settings.setdefault('refinement_scope','all') not in ('all','first'):
            raise ValueError('区域纠错范围要求 all 或 first')
    extra = settings.setdefault('extra_receivers',['coronary_sinus','portal_vein','azygos_vein','vertical_vein'])
    if not isinstance(extra,list) or any(not isinstance(name,str) or not name.strip() for name in extra) or (
            len(set(extra))!=len(extra) or set(extra)&(set(LABELS)|{'unknown'})):
        raise ValueError('扩展受纳对象名称无效')
    if type(settings['case_evidence_mib']) is not int or settings['case_evidence_mib']<1:
        raise ValueError('病例证据容量须为正整数 MiB')
    settings.setdefault('reference_length_mm',2.)
    settings.setdefault('low_quantile',.1)
    protocol = settings.setdefault('caliber_protocol',{})
    if set(protocol)-{'11','12','15'} or any(not isinstance(v.get('source'),str) or not v['source'].strip()
            or not 0<v['ratio_below']<1 for v in protocol.values()):
        raise ValueError('病变比值需要带来源的冻结阈值')
    if not (0<=settings['low_quantile']<=.5 and math.isfinite(settings['reference_length_mm']) and settings['reference_length_mm']>0):
        raise ValueError('低分位点和参考区间长度无效')
    if set(settings)!=required|{'extra_receivers','case_evidence_mib','reference_length_mm','low_quantile','caliber_protocol'} or settings['route']!='Q3-A' or settings['rules_version']!='Q3-20261120':
        raise ValueError('方案A配置字段、路线或规则版本无效')
    if tuple(settings['labels'])!=LABELS or settings['units']!='RAS_mm' or type(settings['geometry_writeback'])!=bool:
        raise ValueError('方案A类别、单位或几何开关无效')
    if config['model']!='q_route1' or config['method']!='M07' or config['local_size']%8:
        raise ValueError('方案A需使用Q兼容的训练框架及8倍数输入尺寸')
    if config['local_size']<16:
        raise ValueError('局部读取尺寸过小')
    if settings['candidate_policy'] not in ('original','venous_extension','landmark_l1') or (
            (settings['candidate_policy']=='landmark_l1')!=(config.get('localizer',{}).get('mode')=='landmark_l1')):
        raise ValueError('候选策略无效')
    if settings['local_mode']=='region_refinement' and (
            settings['candidate_policy']!='landmark_l1' or config['local_size']!=128 or
            config['precision']!='fp32' or config.get('resume_local_1to4')):
        raise ValueError('区域纠错要求 L1、128 分块、FP32 和独立续训状态')
    if settings['local_mode'] not in ('dense','boundary_unet','region_refinement'):
        raise ValueError('局部分割对照类型无效')
    if not (0<settings['merge_cos']<=1 and 0<settings['field_cut']<1 and
        all(math.isfinite(settings[k]) and settings[k]>0 for k in ('ct_difference','merge_mm','field_path_mm'))):
        raise ValueError('轨迹配对、可见性或证据阈值无效')
    for key in ('center_cut','endpoint_cut','junction_cut','base_cut','object_cut','edge_cut','epsilon','expansion_cut','image_center_cut'):
        if not 0<settings[key]<1:
            raise ValueError('概率参数超出范围：'+key)
    for key in ('tau_mm','tail_tau','min_arc_mm','corridor_mm','merge_arc_mm','match_mm','path_search_mm'):
        if not math.isfinite(settings[key]) or settings[key]<=0:
            raise ValueError('几何参数需要有限正值：'+key)
    for key in ('voxel_tile','point_chunk','max_segments','candidate_stride','max_path_nodes','max_empty_batches'):
        if type(settings[key])!=int or settings[key]<1:
            raise ValueError('计算预算需要正整数：'+key)
    if set(settings['targets'])!=set(VESSELS) or any(not v or len(set(v))!=len(v)
            or set(v)-set(LABELS[1:]) or k in v for k,v in settings['targets'].items()):
        raise ValueError('逐支受纳对象字典无效')
    weights = settings['weights']
    if set(weights)!={'seg','center','radius','end','junction','tube','edge','visibility'} or any(
            not math.isfinite(v) or v<=0 for v in weights.values()):
        raise ValueError('损失项权重无效')
    if settings['parent_source']=='route':
        if config['parents']:
            raise ValueError('方案内部训练时由运行目录选择上游')
        config['parents'] = {stage:str(Path(config['run_dir'])/stage/'best.pt') for stage in ('base','localizer')}
    elif settings['parent_source']!='external' or set(config['parents'])!={'base','localizer'}:
        raise ValueError('外部上游需要指定两个相容的检查点')
    if settings['reference_file']:
        settings['reference_file'] = str((root/settings['reference_file']).resolve())


def reference_cases(path):
    if path is None:
        return {}
    value = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    if value['schema']!='q3-independent-1' or value['space']!='RAS_mm':
        raise ValueError('独立参考版本或坐标单位无效')
    from .references import review_reference
    return {name:review_reference(case) for name,case in value['cases'].items()}


def checkpoint_contract(config,prepared,stage):
    from ...artifacts.store import file_digest
    settings = config['q3']
    assets = {}
    if stage=='local':
        for key,filename in config['parents'].items():
            if not Path(filename).is_file():
                raise FileNotFoundError(f'缺少真实{key}检查点。请先训练方案A的{key}阶段或配置外部最佳权重：{filename}')
            assets[key] = file_digest(Path(filename))
        if settings['reference_file']:
            assets['references'] = file_digest(Path(settings['reference_file']))
    if stage=='base' and config['pretrained']:
        assets['pretrained'] = file_digest(Path(config['pretrained']))
    from ...artifacts.store import digest
    physical = stage=='local' or (stage=='localizer' and config.get('localizer',{}).get('mode')=='landmark_l1')
    geometry = {r['case_id']:r.get('patient_geometry') for r in prepared['manifest']['cases']} if physical else {}
    contract = dict(route='Q3-A',stage=stage,inputs={'local':16,'base':1,'localizer':2}[stage],
            units=settings['units'],settings=settings,geometry=digest(geometry),
            classes=prepared['dataset_json']['labels'],assets=assets,seed=config['seed'],
            consumed_source=prepared['identity'])
    # 2026-11-29｜GPT-6｜代码助手2｜新定位配方独立检查点身份。
    if 'localizer' in config:
        contract['localizer'] = config['localizer']
    if stage=='local':
        if config['precision']=='bf16':
            contract['local_precision_protocol'] = 'backbone-bf16-heads-fp32-v1'
        from .l1.space import coordinate_contract,SUPERVISION
        coordinates = coordinate_contract(config,prepared)
        if coordinates:
            contract['coordinates'] = coordinates
            contract['units'] = coordinates['space']
            contract['supervision'] = SUPERVISION
    if stage=='local' and settings['local_mode']=='region_refinement':
        contract['refinement'] = REFINEMENT
    return contract


REFINEMENT = dict(version='region-192-v1',tile=128,core=96,editable=192,
                  folds=2,features=79,thresholds=[0.,.25,.5,.75,1.],
                  selection='native-macro-dice-paired')


def check_parent_source(parent,local):
    a,b = parent['storage'],local['storage']
    fields = ('format','recipe_identity','root')
    if parent['plan']!=local['plan'] or parent.get('source_scope')!=local.get('source_scope') or any(
            a.get(k)!=b.get(k) for k in fields):
        raise ValueError('上游的输入来源、范围或配方不同')
    shared = a['cases'].keys() & b['cases'].keys()
    if not shared or any(a['cases'][k]!=b['cases'][k] for k in shared):
        raise ValueError('相交的实际病例版本无法核对')
    def records(prepared):
        return {r['case_id']:tuple(r.get(k) for k in ('patient','q_group','source_role','sha256','source_stamp'))
                for r in prepared['manifest']['cases']}
    if records(parent)!=records(local):
        raise ValueError('上游原始病例、患者或冻结角色不同')


def require_prediction_contract(state,config,prepared):
    contract = state['q3_contract']
    precision = 'backbone-bf16-heads-fp32-v1' if config['precision']=='bf16' else None
    if contract.get('local_precision_protocol')!=precision:
        raise ValueError('局部检查点的骨干与输出头精度合同不同')
    from .l1.space import coordinate_contract,SUPERVISION
    if config['q3']['local_mode']=='region_refinement' and contract.get('refinement')!=REFINEMENT:
        raise ValueError('纠错检查点协议不匹配')
    if contract.get('coordinates',{})!=coordinate_contract(config,prepared):
        raise ValueError('局部检查点的预处理坐标合同不同')
    if coordinate_contract(config,prepared) and contract.get('supervision')!=SUPERVISION:
        raise ValueError('ImageCHD局部检查点的缺标辅助监督合同不同')
    if contract.get('localizer')!=config.get('localizer'):
        raise ValueError('局部检查点的定位器科学身份不符')
    if state['stage']!='local' or contract['route']!='Q3-A' or contract['stage']!='local' or (
        contract['inputs']!=16 or contract['classes']!=prepared['dataset_json']['labels']
        or contract['settings']!=config['q3']):
        raise ValueError('完整推理需要方案A已训练的局部检查点及相符的类别和几何合同')
    for key in ('base','localizer'):
        if state['parent_models'][key]['q3_parent_sha256']!=contract['assets'][key]:
            raise ValueError('固定上游来源与检查点合同不一致')
