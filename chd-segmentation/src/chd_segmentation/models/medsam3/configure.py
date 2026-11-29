from pathlib import Path
import os

import yaml

from ...artifacts.store import read_json,require_output
from .datasets import inputs,LABELS,split_key


def generate(root,manifest=None,cohort=None,python=None,official_root=None,weights_dir=None,dataset=None,fold=0):
    root = Path(root).resolve(strict=True)
    course = root/'course/chd-segmentation'
    dataset = dataset or (read_json(manifest)['dataset'] if manifest else 'chd1282')
    if dataset not in LABELS or type(fold) is not int or fold<0:
        raise ValueError('数据集或折号无效')
    manifest = Path(manifest).resolve(strict=True) if manifest else course/'inputs'/f'{dataset}_manifest.json'
    cohort = Path(cohort).resolve(strict=True) if cohort else course/'inputs'/('imagechd_splits.json' if dataset=='imagechd' else 'chd1282_cohort.json')
    source = read_json(manifest)
    if source['dataset'] != dataset or source.get('binding_required',True):
        raise ValueError('需要已绑定数据集清单；先执行bind-inputs')
    data_root = Path(source['data_root'])
    if not data_root.is_absolute() or not data_root.is_dir():
        raise ValueError('绑定清单的data_root需要是当前机器上的实际绝对目录')
    cases,patients = {'train':[],'val':[]},{'train':set(),'val':set()}
    split_config = dict(dataset=dataset,fold=fold,manifest=str(manifest),cohort=str(cohort),data_root=str(data_root))
    source = inputs(split_config)
    seen = set()
    for row in source['cases']:
        name = row['case_id']
        if name in seen:
            raise ValueError('病例清单包含重复case_id')
        seen.add(name)
        if row['roles'] not in (['train'],['validation']):
            continue
        group = 'train' if row['roles']==['train'] else 'val'
        cases[group].append(name)
        patients[group].add(split_key(row,split_config))
    if not all(cases.values()) or patients['train'] & patients['val']:
        raise ValueError('训练验证必须非空且按冻结划分单位分离')
    official = Path(official_root).resolve() if official_root else root/'data/dependencies/MedSAM3'
    weights = Path(weights_dir).resolve() if weights_dir else root/'data/pretrained/MedSAM3'
    executable = Path(python).resolve() if python else root/'env/chd-medsam3/bin/python'
    templates = Path(__file__).parents[4]/'configs/models'
    base = yaml.safe_load((templates/'medsam3.yaml').read_text(encoding='utf-8'))
    training = yaml.safe_load((templates/'medsam3_finetune.yaml').read_text(encoding='utf-8'))
    base.update(manifest=str(manifest),cohort=str(cohort),data_root=str(data_root),
        work_root=str(course),registry_root=str(course/'resources'),python=str(executable),
        official_root=str(official),official_config=str(official/'configs/full_lora_config.yaml'),
        bpe_path=str(official/'sam3/assets/bpe_simple_vocab_16e6.txt.gz'),
        base_weights=str(weights/'sam3.pt'),lora_weights=str(weights/'best_lora_weights.pt'),
        orientation_evidence='沿用冻结CHD1282清单的RAS研究约定与共享数组索引；未认证扫描坐标')
    base.update(dataset=dataset,fold=fold)
    base_name = 'medsam3.yaml' if dataset=='chd1282' else f'medsam3_imagechd_fold{fold}.yaml'
    train_name = 'medsam3_finetune.yaml' if dataset=='chd1282' else f'medsam3_imagechd_fold{fold}_finetune.yaml'
    run_name = 'medsam3-medical-lora' if dataset=='chd1282' else f'medsam3-imagechd-fold{fold}-medical-lora'
    if dataset=='imagechd':
        base.update(geometry_policy='matching_affine_author_spacing',
            orientation_evidence='沿用ImageCHD原始数组及空间头，图像标签affine核对；未认证RAS或DICOM坐标',
            intensity_evidence='显式采用CT强度窗的研究假设，原始灰度HU单位尚未独立核实')
        training['classes'] = list(range(1,len(LABELS[dataset])))
    training.update(base_config=base_name,run_dir=str(course/'runs'/run_name),
        train_cases=sorted(cases['train']),val_cases=sorted(cases['val']))
    # 2026-11-29，模型未提供，代码助手3：线程总额按当前主机生成，保留各rank计算线程。
    world = base['resources']['gpu_count']
    threads = min(64, max(2*world, (os.cpu_count() or 1)//2))
    base['resources']['cpu_threads'] = threads
    base['prompt_batch_size'] = len(LABELS[dataset])-1
    training['workers'] = min(8, max(1, threads//world//2))
    training['prefetch'] = training['workers']
    output = require_output(course/'configs',root,[data_root,official,manifest.parent,Path(__file__).parents[2]])
    values = {base_name:base,train_name:training}
    encoded = {output/name:yaml.safe_dump(value,allow_unicode=True,sort_keys=False) for name,value in values.items()}
    # 写入前检查两个目标，保留用户已编辑的配置。
    for path,text in encoded.items():
        if path.is_symlink() or path.exists() and (not path.is_file() or path.read_text(encoding='utf-8') != text):
            raise FileExistsError('已有配置不同，保留原文件：'+str(path))
    output.mkdir(parents=True,exist_ok=True)
    created = []
    for path,text in encoded.items():
        if not path.exists():
            with path.open('x',encoding='utf-8',newline='\n') as stream:
                stream.write(text)
            created.append(str(path))
    material_fields = ('python','base_weights','lora_weights','official_config','bpe_path')
    return dict(state='configured',files=[str(path) for path in encoded],created=created,
        dataset=dataset,fold=fold,cases={key:len(value) for key,value in cases.items()},data_root=str(data_root),
        missing_materials=[key for key in material_fields if not Path(base[key]).is_file()],
        model_loaded=False,data_voxels_read=False,training_updates=0,
        validation_scope='配置生成与冻结名单；材料完整性、环境、GPU容量及运行仍需check-training和局部测试')
