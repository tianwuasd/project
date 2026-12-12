# 2026-11-29｜GPT-6｜代码助手2｜L1科学身份与配置。
# 2026-12-12｜先心代码助手2-2｜有界定位器使用独立科学版本。
from pathlib import Path
import math

from ....artifacts.store import file_digest,read_json


VERSION = 'q3-a-l1-20261129-v1'
BOUNDED_VERSION = 'q3-a-l1-bounded-20261212-v1'
NAMES = ('aortic_outflow_interface','pulmonary_interface_proxy','pulmonary_venous_interface',
         'caval_atrial_interface','septal_interface_proxy','aortic_arch_isthmus')


def configure(value,root):
    defaults = dict(mode='landmark_l1',version=VERSION,pool_stride=2,num_landmarks=6,offset_channels=18,
        enabled_tasks=[0,1,2,3,4],radius_mm=4.,sigma_mm=2.,threshold=.15,low_conf_threshold=.25,nms_size=5,
        max_peaks_per_channel=64,landmark_overrides=None,overrides_sha256=None,max_input_size=None)
    if not isinstance(value,dict) or set(value)-defaults.keys():
        raise ValueError('L1定位器配置字段无效')
    result = {**defaults,**value}
    limit = result['max_input_size']
    if limit is not None and (type(limit) is not int or limit<8 or limit%8):
        raise ValueError('L1最大输入边长必须是正的8的倍数')
    version = VERSION if limit is None else BOUNDED_VERSION
    if 'version' not in value:
        result['version'] = version
    if result['version']!=version or any(result[k]!=defaults[k] for k in ('mode','pool_stride','num_landmarks','offset_channels')):
        raise ValueError('L1版本、池化及逐通道偏移布局必须相符')
    if limit is None:
        del result['max_input_size']
    if any(type(result[k]) not in (float,int) or not math.isfinite(result[k]) or result[k]<=0
           for k in ('radius_mm','sigma_mm','threshold','low_conf_threshold')) or not (
           result['threshold']<=result['low_conf_threshold']<1):
        raise ValueError('L1毫米尺度与置信阈值无效')
    if type(result['nms_size']) is not int or result['nms_size']<1 or result['nms_size']%2!=1 or (
            type(result['max_peaks_per_channel']) is not int or result['max_peaks_per_channel']<2):
        raise ValueError('L1峰值邻域与数量上限无效')
    tasks = result['enabled_tasks']
    if not isinstance(tasks,list) or not tasks or any(type(k) is not int or not 0<=k<6 for k in tasks) or len(set(tasks))!=len(tasks):
        raise ValueError('L1启用通道需为不重复的0到5索引')
    if result['landmark_overrides'] is not None:
        path = (Path(root)/result['landmark_overrides']).resolve(strict=True)
        actual = file_digest(path)
        if result['overrides_sha256'] not in (None,actual):
            raise ValueError('独立地标参考内容与冻结摘要不同')
        result.update(landmark_overrides=str(path),overrides_sha256=actual)
    elif result['overrides_sha256'] is not None or 5 in tasks:
        raise ValueError('弓峡部通道启用需要独立参考及新训练配方')
    return result


def overrides(settings):
    path = settings['landmark_overrides']
    if path is None:
        return {}
    if file_digest(Path(path))!=settings['overrides_sha256']:
        raise ValueError('冻结地标参考发生变化')
    value = read_json(path)
    if value.get('schema')!='q3-a-l1-landmarks-v1' or value.get('space')!='RAS_mm' or not isinstance(value.get('cases'),dict):
        raise ValueError('独立地标参考需要具名RAS毫米协议')
    return value['cases']
