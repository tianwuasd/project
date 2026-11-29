import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

ROOT = Path('D:/projects/back/t17/chd-q-json-20261129')
NAMES = ['ct_1126','ct_1161']
os.environ.update(CHD_Q_MEMORY_TEST_ROOT=str(ROOT),CHD_RUNTIME_DIR=str(ROOT/'runtime'),
    PYTHONDONTWRITEBYTECODE='1',TEMP=str(ROOT/'system-temp'),TMP=str(ROOT/'system-temp'),
    MPLCONFIGDIR=str(ROOT/'system-temp/matplotlib'))


def run(args):
    import numpy as np
    import psutil
    import torch
    from monai.data.utils import compute_importance_map
    from verify_q_local_memory_real import bundles,prepare
    from chd_segmentation.artifacts.store import read_json,write_json
    from chd_segmentation.data.dataset import CaseDataset
    from chd_segmentation.acceleration import ResourceSession,RuntimeRequest,ResourceDemand
    from chd_segmentation.acceleration.legacy import SessionGuard
    from chd_segmentation.config import DEFAULTS
    from chd_segmentation.models.q_route1.local_inputs import LocalWorkspace
    from chd_segmentation.prediction.blocks import window_inputs
    from chd_segmentation.prediction.frozen_windows import network_output
    from chd_segmentation.prediction.slabs import SlabWriter
    from concurrent.futures import ThreadPoolExecutor

    torch.set_num_threads(1)
    args.case_names = NAMES
    args.roi_xyz = [[192,272],[192,272],[200,280]]
    args.target_spacing_xyz = [.91797,.91797,1.5]
    prepared_path = ROOT/'prepared.json'
    if not prepared_path.exists():
        write_json(prepared_path,prepare(ROOT,args))
    prepared = read_json(prepared_path)
    bundle,_ = bundles(ROOT,prepared,args.pretrained,NAMES)
    dataset = CaseDataset(prepared,dict(cache_bytes=0))
    resources = dict(DEFAULTS['resources'],device='cpu',cpu_threads=1,cpu_processes=1,
        memory_limit_bytes=8*2**30,reserve_ram_bytes=256*2**20,ram_fraction=.8,max_wait=60)
    request = RuntimeRequest(str(ROOT),'json-progress',ROOT/'resources',ROOT/'resource-log',resources,
        ResourceDemand(fixed_bytes=2*2**30,cpu_slots=1,local_batches=[1]))
    result = dict(cases=[],optimizer_updates=0,scope='两例原始80³区域；CPU；每例一个64³窗口')
    with ResourceSession(request) as session,SessionGuard(session.handle) as guard:
        guard.config = dict(resources=resources)
        for name in NAMES:
            began = perf_counter()
            entry = dataset.get(name)
            patch = tuple(bundle.spec['patch'])
            shape = tuple(entry['image'].shape[1:])
            padded = tuple(max(n,p) for n,p in zip(shape,patch))
            before = tuple((n-s)//2 for n,s in zip(padded,shape))
            array = window_inputs(entry['image'],[tuple(slice(0,p) for p in patch)],before,shape)
            forward = perf_counter()
            with guard.admit(128*2**20,label='real-window'),torch.inference_mode():
                logits = network_output(bundle.base,torch.from_numpy(array))[0]
                expected = logits.softmax(0).numpy()
                weight = compute_importance_map(patch,mode='gaussian',dtype=torch.float32).numpy()
                sums = np.array(logits.numpy()*weight,copy=True)
                counts = np.array(weight,copy=True)
            forward_seconds = perf_counter()-forward
            directory = ROOT/name
            directory.mkdir(exist_ok=True)
            config = dict(bundle.config,work_root=str(ROOT),run_dir=str(directory/'log'),
                logging=dict(heartbeat_seconds=0,case_details=False))
            with LocalWorkspace(config,dict(case=name,case_id=name),8*2**20,guard,
                                directory=directory,storage='disk') as work:
                target = work.create('logits',sums.shape,np.float32)
                writer = SlabWriter(work,target,sums,counts,None)
                with ThreadPoolExecutor(1) as pool:
                    pool.submit(writer.write,np.int64(0),np.int64(17)).result()
                    pool.submit(writer.write,np.int64(17),np.int64(patch[0])).result()
                np.testing.assert_allclose(target,expected,atol=5e-5,rtol=5e-4)
                error = float(np.abs(target-expected).max())
                work.take(target,directory/'probability.npy')
                del target
            np.testing.assert_allclose(np.load(directory/'probability.npy'),expected,atol=5e-5,rtol=5e-4)
            events = [json.loads(line) for line in (directory/'log/events.jsonl').read_text(encoding='utf-8').splitlines()]
            progress = [e for e in events if e.get('phase')=='probability_slabs']
            assert [e['completed'] for e in progress]==[17,patch[0]]
            assert type(writer.completed) is int
            result['cases'].append(dict(case_id=name,processed_shape=shape,window_shape=patch,
                max_error=error,completed=[e['completed'] for e in progress],written_bytes=writer.bytes,
                seconds=perf_counter()-began,forward_seconds=forward_seconds,write_seconds=writer.seconds,
                voxels_per_second=np.prod(patch).item()/(perf_counter()-began)))
    result['peak_rss_bytes'] = psutil.Process().memory_info().peak_wset
    result['vram_peak_bytes'] = None
    result['state'] = 'passed'
    write_json(ROOT/'result.json',result)


def main():
    parser = argparse.ArgumentParser()
    for name in ('manifest','data-root','pretrained','report'):
        parser.add_argument('--'+name,required=True)
    parser.add_argument('--child',action='store_true')
    args = parser.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True)
    (ROOT/'system-temp').mkdir(exist_ok=True)
    if args.child:
        run(args)
        return
    began = perf_counter()
    original = [Path(args.pretrained),*[Path(args.data_root)/(n+s) for n in NAMES for s in ('_image.nii.gz','_label.nii.gz')]]
    def checksum(path):
        with path.open('rb') as stream:
            return hashlib.file_digest(stream,'sha256').hexdigest()
    hashes = {str(p):checksum(p) for p in original}
    subprocess.run([sys.executable,'-B',str(Path(__file__)),'--child',*sys.argv[1:]],check=True)
    assert all(checksum(Path(p))==sha for p,sha in hashes.items())
    result = json.loads((ROOT/'result.json').read_text(encoding='utf-8'))
    files = [p for p in ROOT.rglob('*') if p.is_file()]
    result.update(seconds=perf_counter()-began,files=len(files),bytes=sum(p.stat().st_size for p in files),
                  original_hashes=hashes,original_unchanged=True)
    assert result['files']<=650 and result['bytes']<=512*2**20
    Path(args.report).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(state='passed',seconds=result['seconds'],files=result['files'],bytes=result['bytes'])))


if __name__=='__main__':
    main()
