from copy import deepcopy
import numpy as np
import torch


def counts(patient,fields):
    return patient,{k:n for k,(_,n) in fields.items()}


def read_patch(entry,window):
    # 2026-12-02｜GPT-6｜代码助手2｜消费公共patch_region已固定的region/padding，不再次抽样。
    if window is None:
        raise ValueError('Q3基座重放需要预先固定的区域与补齐记录')
    region,padding = window
    image = np.pad(entry["image"][(slice(None), *region)], ((0, 0), *padding))
    label = np.pad(entry["label"][region], padding, constant_values=-1)
    return np.array(image, copy=True), np.array(label, dtype=np.int64, copy=True)


def sample_counts(bundle,entry,rng):
    device = bundle.device
    window = None
    if bundle.stage=='base':
        from ...data.dataset import patch_region
        window = patch_region(entry,[bundle.config['patch']]*3,rng,.33)
    state = (deepcopy(rng.bit_generator.state),torch.get_rng_state(),
        torch.cuda.get_rng_state(device) if device.type=='cuda' else None)
    with torch.no_grad():
        # 定位字段分母只取决于真实监督掩膜，统计阶段无需执行模型。
        if bundle.stage=='local':
            from .retention import RetainedPayload
            sample = bundle.prepare_local_sample(entry,rng)
            # 候选只抽取一次；重放从抽取后的NumPy状态开始，沿用原Torch状态。
            state = (deepcopy(rng.bit_generator.state),state[1],state[2])
            retained = RetainedPayload(bundle.guard,sample,'q3_local_sample',release=bundle.q3_cache.clear)
            window = dict(retained=retained)
            complete = False
            try:
                if sample['empty']:
                    result = sample['patient'],{}
                elif sample['reference']:
                    result = bundle.prepared_local_fields(sample,counts)
                else:
                    result = sample['patient'],dict(sample['geometry']['counts'])
                complete = True
            finally:
                if not complete:
                    retained.close()
        else:
            result = bundle.locator_counts(entry) if bundle.stage=='localizer' else bundle.training_fields(entry,rng,counts,window)
    return entry['case_id'],state,result,window


def replay_fields(bundle,dataset,batch,gather,config,technical_probe):
    from .supervision import segmentation_gradients
    weights = bundle.weights(gather)
    totals = {k:{} for k in weights}
    for rank in gather([record[2] for record in batch]):
        for pid,fields in rank:
            for k,n in fields.items():
                totals[k][pid] = totals[k].get(pid,0)+n
    loss_sum,probes = 0.,[]
    device = bundle.device
    for name,(np_state,cpu,cuda),expected,window in batch:
        rng = np.random.default_rng()
        rng.bit_generator.state = np_state
        def backward(pid,fields):
            if counts(pid,fields)!=expected:
                raise ValueError('固定患者、裁剪或重算分母发生变化')
            if not fields:
                return 0.
            if technical_probe:
                probes.append(segmentation_gradients(bundle.model,[(pid,fields)]))
            loss = sum(value*(weights[k]/(len(totals[k])*totals[k][pid])) for k,(value,_) in fields.items())
            if not torch.isfinite(loss):
                raise FloatingPointError('患者监督损失非有限')
            if loss.requires_grad:
                loss.backward()
            return float(loss.detach())
        with torch.random.fork_rng(devices=[device] if cuda is not None else []):
            torch.set_rng_state(cpu)
            if cuda is not None:
                torch.cuda.set_rng_state(cuda,device)
            with torch.autocast(device.type,dtype=torch.bfloat16,enabled=config['precision']=='bf16'):
                if bundle.stage=='local':
                    retained = window['retained']
                    try:
                        loss_sum += bundle.prepared_local_fields(retained.value,backward)
                    finally:
                        retained.close()
                    continue
                source = dataset.source
                directory = source.root/source.cases[name]['key'][:16]
                metadata_bytes = 2**20+64*(directory/'case.json').stat().st_size
                from .resources import active_resources
                with active_resources(bundle.guard,torch.device('cpu'),metadata_bytes,0,'q3_replay_metadata'):
                    entry = source.open(name,with_label=True,with_locations=False)
                    loss_sum += bundle.training_fields(entry,rng,backward,window)
                    del entry
    return loss_sum,{k:len(v) for k,v in totals.items()},{k:sum(v.values()) for k,v in totals.items()},probes
