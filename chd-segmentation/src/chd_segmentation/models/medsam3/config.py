from pathlib import Path
import math

import yaml

from ...config import DEFAULTS, _merge, validate_resources
from .datasets import LABELS,prompts


PROMPTS = prompts('chd1282')


def load_config(path):
    path = Path(path).resolve(strict=True)
    raw = yaml.safe_load(path.read_text(encoding='utf-8'))
    required = {
        'model', 'manifest', 'data_root', 'cohort', 'work_root', 'registry_root', 'python',
        'official_root', 'base_weights', 'lora_weights', 'official_config', 'bpe_path',
        'orientation_evidence', 'spacing_policy', 'geometry_policy', 'intensity_evidence',
    }
    defaults = dict(
        device='cuda', precision='fp32', resolution=1008, gray_window=[-160., 240.],dataset='chd1282',fold=0,
        intensity_semantics='hu', source_mean=None, source_std=None, prompts=None,
        detection_threshold=.5, nms_iou_threshold=.5, coverage='all', slices=None,
        fixed_ram_bytes=8 * 2**30, workspace_bytes=2**30, estimated_vram_bytes=8 * 2**30,
        resources={}, heartbeat_seconds=15, worker_timeout_seconds=None, capacity_probe_bytes=0,
        prompt_batch_size=2, output_commit_slices=32, output_commit_seconds=30)
    if not isinstance(raw, dict) or not required <= raw.keys() or set(raw) - required - defaults.keys():
        raise ValueError('MedSAM3配置缺少必需字段或包含未知字段')
    config = {**defaults, **raw}
    if config['dataset'] not in LABELS or type(config['fold']) is not int or config['fold'] < 0:
        raise ValueError('MedSAM3需要已支持的数据集和非负折号')
    expected_prompts = prompts(config['dataset'])
    config['prompts'] = expected_prompts if config['prompts'] is None else config['prompts']
    if type(config['capacity_probe_bytes']) is not int or config['capacity_probe_bytes'] < 0:
        raise ValueError('首次容量检查显存上限需要非负整数')
    if config['model'] != 'medsam3' or config['resolution'] != 1008:
        raise ValueError('MedSAM3固定使用所选官方1008图像配方')
    if config['device'] not in ('cpu','cuda') or config['precision'] not in ('fp32','bf16'):
        raise ValueError('设备和精度必须显式支持，禁止自动替换')
    if config['device'] == 'cpu' and config['precision'] != 'fp32':
        raise ValueError('显式CPU配方使用fp32')
    geometry = 'shared_index_excel' if config['dataset']=='chd1282' else 'matching_affine_author_spacing'
    if config['geometry_policy'] != geometry or config['spacing_policy'] != 'author_excel':
        raise ValueError('空间策略必须匹配数据集及作者间距合同')
    if any(not isinstance(config[k], str) or not config[k].strip()
           for k in ('orientation_evidence', 'intensity_evidence')):
        raise ValueError('必须记录空间约定及强度假设的证据')
    if config['intensity_semantics'] not in ('hu', 'windowed_uint8', 'zscore_clipped_hu'):
        raise ValueError('MedSAM3输入强度语义无效')
    if config['intensity_semantics'] == 'zscore_clipped_hu' and (
            any(type(config[k]) not in (int, float) or not math.isfinite(config[k])
                for k in ('source_mean', 'source_std')) or config['source_std'] <= 0):
        raise ValueError('撤销标准化需要明确有限mean及正std')
    window = config['gray_window']
    if len(window) != 2 or not all(math.isfinite(v) for v in window) or window[0] >= window[1]:
        raise ValueError('CT窗需要两个递增有限数值')
    if config['prompts'] != expected_prompts:
        raise ValueError('文本提示必须匹配公共数据集类别顺序，不读取真值生成提示')
    for key in ('detection_threshold', 'nms_iou_threshold'):
        if not 0 < float(config[key]) < 1:
            raise ValueError('检测及NMS阈值必须位于0与1之间')
    if config['coverage'] not in ('all', 'selected'):
        raise ValueError('coverage必须是all或selected')
    if config['coverage'] == 'selected' and (not isinstance(config['slices'], dict) or not config['slices']):
        raise ValueError('部分覆盖需要逐例预先指定切片索引')
    if config['coverage'] == 'all' and config['slices'] is not None:
        raise ValueError('整例模式不能包含切片子集')
    for key in ('fixed_ram_bytes', 'workspace_bytes', 'estimated_vram_bytes',
                'heartbeat_seconds', 'prompt_batch_size', 'output_commit_slices', 'output_commit_seconds'):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError('预算及超时需要正整数：' + key)
    if config['worker_timeout_seconds'] is not None and (
            type(config['worker_timeout_seconds']) is not int or config['worker_timeout_seconds'] < 1):
        raise ValueError('显式预测时限需要正整数或null')
    path_fields = required - {
        'model', 'orientation_evidence', 'spacing_policy', 'geometry_policy', 'intensity_evidence'}
    for key in path_fields:
        config[key] = str((path.parent / Path(config[key])).resolve())
    resources = _merge(DEFAULTS['resources'], config['resources'])
    resources.update(device=config['device'], cpu_processes=1, workers=0, precision=config['precision'])
    if resources['min_gpus'] not in (None,resources['gpu_count']):
        raise ValueError('MedSAM3检查点使用固定卡数；min_gpus需为空或等于gpu_count')
    batch = sum(resources['batch_layout']) if resources['batch_layout'] else resources['gpu_count']
    if resources['ram_fraction'] > .8 or resources['memory_limit_bytes'] > 100_000_000_000:
        raise ValueError('MedSAM3不继承技术测试内存豁免')
    validate_resources(resources, batch)
    resources['max_wait'] = resources['wait_seconds']
    config['resources'] = resources
    return config
