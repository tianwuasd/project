# 2026-11-29，模型未提供，代码助手3：复用公共双数据集标签及冻结划分接口。
from pathlib import Path

from ...artifacts.store import read_json
from ...datasets.manifest import LABELS,load_manifest
from ...datasets.splits import apply_split


TEXT = dict(LV='left ventricle',RV='right ventricle',LA='left atrium',RA='right atrium',
    AO='aorta',PA='pulmonary artery',Myo='myocardium',SVC='superior vena cava',
    IVC='inferior vena cava',PV='pulmonary veins')


def prompts(dataset):
    return {index:TEXT[label] for index,label in enumerate(LABELS[dataset]) if index}


def inputs(config):
    dataset = config.get('dataset','chd1282')
    source = read_json(config['manifest'])
    manifest = load_manifest(config['manifest'],dataset,source['scope'],allow_unassigned=True)
    if Path(manifest['data_root']).resolve() != Path(config['data_root']).resolve():
        raise ValueError('配置与绑定清单的数据根目录不同')
    return apply_split(manifest,dict(fold=config.get('fold',0),split=dict(
        path=config['cohort'],format='auto',id_field='case_id',unit='auto')),allow_subset=True)


def split_key(row,config):
    return row['case_id'] if config.get('dataset','chd1282')=='imagechd' else row['patient']
