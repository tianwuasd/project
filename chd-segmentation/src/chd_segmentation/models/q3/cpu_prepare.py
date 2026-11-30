import numpy as np
import math

from ..q_route1.adapter import allowed
from ..q_route1.preparation import preparation
from ..q_route1.training_inputs import prepare_inputs,pooled_image
from ..q_route1.targets import build_heatmap_targets


def target_inputs(config,guard,entry,stage):
    def whole(_):
        raw = np.asarray(entry['label'])
        return build_heatmap_targets(allowed(raw,entry['unknown_classes'],'chd1282'),
            raw>=0,entry['processed_spacing'])
    with preparation(config,guard,entry,stage) as runtime:
        if runtime is None:
            return whole(0)
        pooled = math.prod(math.ceil(n/32)*8 for n in entry['label'].shape)
        amount = int(entry['label'].size*192+pooled*15+2**20)
        _,free = runtime.executor._available()
        if amount<=min(free,runtime.executor.settings['max_block_bytes']):
            result = []
            runtime.map((0,),amount,whole,lambda _,value:result.append(value))
            return result[0]
        _,_,heat,mask = prepare_inputs(entry,'chd1282',config.get('cpu_preparation',{}).get('block_bytes',2*2**30),
            guard=guard,parallel=runtime)
    return heat,mask


def pooled_input(config,guard,entry,stage):
    with preparation(config,guard,entry,stage) as runtime:
        return pooled_image(entry,config.get('cpu_preparation',{}).get('block_bytes',2*2**30),
            use_label=False,guard=guard,parallel=runtime)


def label_support(config,guard,entry,label,unknown,stage,native=None):
    from .dataset import canonical_support
    if native is not None:
        from .dataset import canonical_labels
        label,unknown = canonical_labels(label,unknown,native)
    with preparation(config,guard,entry,stage) as runtime:
        return canonical_support(label,unknown,parallel=runtime)
