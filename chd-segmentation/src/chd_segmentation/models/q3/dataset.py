# 2026-11-30｜GPT-6｜代码助手2｜原生类别、未知监督与统一局部概率的映射。
import numpy as np

from .space import LABELS


def native_labels(prepared):
    labels = prepared['dataset_json']['labels']
    expected = set(LABELS) if prepared['dataset']=='chd1282' else set(LABELS)-{'PV','SVC','IVC'}
    if prepared['dataset'] not in ('chd1282','imagechd') or set(labels)!=expected or (
            set(labels.values())!=set(range(len(labels))) or labels.get('background')!=0):
        raise ValueError('Q3需要具名CHD1282或ImageCHD类别及背景序号0')
    return tuple(sorted(labels,key=labels.get))


def canonical_labels(raw,unknown,native):
    raw = np.asarray(raw)
    if not ((raw>=-1)&(raw<len(native))).all():
        raise ValueError('原生标签超出数据集类别范围')
    if any(type(i) not in (int,np.int64,np.int32) or not 0<=i<len(native) for i in unknown):
        raise ValueError('未知标签超出原生类别范围')
    lookup = np.asarray([LABELS.index(name) for name in native],dtype=np.int16)
    missing = set(range(11))-set(map(int,lookup))
    missing.update(int(lookup[i]) for i in unknown)
    return np.where(raw<0,-1,lookup[raw.clip(0)]),sorted(missing)


# 2026-12-01｜GPT-6｜代码助手2｜定位监督按块转换原生类别，保留相同未知集合。
class CanonicalLabelArray:
    def __init__(self, array, unknown, native):
        self.array,self.native,self.unknown = array,tuple(native),tuple(unknown)
        self.shape,self.size,self.ndim = array.shape,array.size,array.ndim
        self.dtype = np.dtype(np.int16)
        self.nbytes = self.size*self.dtype.itemsize
        mapping = [LABELS.index(name) for name in native]
        self.unknown_classes = sorted((set(range(11))-set(mapping))|{mapping[i] for i in unknown})

    def __getitem__(self, section):
        return canonical_labels(self.array[section],self.unknown,self.native)[0]

    def __array__(self, dtype=None, copy=None):
        value = self[tuple(slice(None) for _ in self.shape)]
        return value.astype(dtype,copy=True) if dtype is not None else value

    def release_pages(self):
        from ...artifacts.cache import release_private_mapping
        if isinstance(self.array,np.memmap):
            release_private_mapping(self.array)


# 2026-11-30｜GPT-6｜代码助手2｜规范标签的许可集合及显式输出通道。
def canonical_support(label,unknown,*,order=LABELS,parallel=None):
    if len(order)!=len(LABELS) or set(order)!=set(LABELS) or not ((label>=-1)&(label<11)).all():
        raise ValueError('Q3规范标签或许可集合输出类别无效')
    if any(type(i) not in (int,np.int64,np.int32) or not 0<=i<11 for i in unknown):
        raise ValueError('Q3未知类别超出规范标签范围')
    indices = [LABELS.index(name) for name in order]
    if parallel is None:
        support = np.stack([label==i for i in indices])
    else:
        support = np.empty((11,*label.shape),dtype=bool)
        parallel.map(range(11),int(label.size*3),lambda i:label==indices[i],
                     lambda i,value:support.__setitem__(i,value))
    for i in unknown:
        support[indices.index(i)] |= label==0
    support[:,label==-1] = True
    return support


def unannotated_labels(native,unknown):
    if set(native)-set(LABELS) or any(not 0<=i<len(native) for i in unknown):
        raise ValueError('病例缺标声明与原生类别不符')
    return tuple(name for name in LABELS if name not in native or name in {native[i] for i in unknown})


def project_probabilities(value,native):
    # 未标注的内部类别归入原生背景，保持总概率及相同投影下的局部差值。
    indices = [LABELS.index(name) for name in native]
    result = value[:,indices].clone()
    missing = sorted(set(range(11))-set(indices))
    if missing:
        result[:,0] += value[:,missing].sum(1)
    return result


def export_blocks(value,native,workspace):
    from ..q_route1.events import CLASSES
    from ..stunet.streaming import tiles
    order = [CLASSES.index(name) for name in LABELS]
    for section in tiles(tuple(value.shape[-3:]),max(1,workspace.block_bytes//160)):
        with workspace.boundary():
            index = (slice(None),slice(None),*section)
            projected = project_probabilities(value[index][:,order],native)
            value[(slice(None),slice(0,len(native)),*section)] = projected
    return value[:,:len(native)]


def case_rows(prepared):
    if prepared['dataset']=='chd1282':
        return {row['case_id']:row for row in prepared['manifest']['cases']}
    unit = prepared['manifest'].get('split_source',{}).get('unit',
        'case' if prepared['dataset']=='imagechd' else 'patient')
    rows = {}
    for row in prepared['manifest']['cases']:
        identity = row['case_id'] if prepared['dataset']=='imagechd' and unit=='case' else row.get('patient')
        if not identity:
            raise ValueError('Q3输入缺少分母单位对应的身份')
        rows[row['case_id']] = dict(row,patient=identity)
    return rows
