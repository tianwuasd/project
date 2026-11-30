# 2026-11-30，模型未提供，先心代码助手1-2：两个真实病例的头信息和资源预算保存检查，零更新。
import argparse
import ast
from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import types
from unittest import TestCase


def historical(path,name,revision):
    source = subprocess.check_output(['git','show',revision+':'+path],cwd=PROJECT).decode('utf-8')
    module = types.ModuleType(name)
    module.__package__ = name.rsplit('.',1)[0]
    sys.modules[name] = module
    exec(compile(source,path,'exec'),module.__dict__)
    return module


PROJECT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',required=True)
    parser.add_argument('--report',required=True)
    parser.add_argument('--manifest',required=True)
    parser.add_argument('--data-root',required=True)
    parser.add_argument('--baseline',default='2ac937f1d0c90a561bf438464966bf815078bb66')
    args = parser.parse_args()
    root = Path(args.root).resolve()
    root.mkdir(parents=True,exist_ok=True)
    temporary = root/'temporary'
    temporary.mkdir(exist_ok=True)
    os.environ.update(CHD_RUNTIME_DIR=str(root/'runtime'),TEMP=str(temporary),TMP=str(temporary),
        TMPDIR=str(temporary),MPLCONFIGDIR=str(temporary/'matplotlib'),PYTHONDONTWRITEBYTECODE='1')
    os.environ.pop('CHD_CODE_SNAPSHOT',None)
    sys.dont_write_bytecode = True
    sys.path.insert(0,str(PROJECT/'src'))
    import nibabel as nib
    import numpy as np
    import psutil
    from chd_segmentation.artifacts.store import read_json,write_json,json_dumps,digest,json_data
    from chd_segmentation.observability.events import event
    from chd_segmentation.models.memory import case_estimates,memory_profile
    from chd_segmentation.models.q_route1.local_cache import disk_plan
    from chd_segmentation.config import DEFAULTS
    from chd_segmentation import cli,models_cli

    began = perf_counter()
    names = ('ct_1126','ct_1161')
    manifest = read_json(args.manifest)
    rows = [deepcopy(next(row for row in manifest['cases'] if row['case_id']==name)) for name in names]
    headers = {}
    for index,row in enumerate(rows):
        row['roles'] = ['train' if index==0 else 'validation']
        for kind in ('image','label'):
            path = Path(args.data_root)/row[kind]
            row[kind] = str(path)
            header = nib.load(path).header
            headers[str(path)] = dict(shape=list(header.get_data_shape()),
                header_sha256=hashlib.sha256(header.binaryblock).hexdigest(),
                bytes=path.stat().st_size,mtime_ns=path.stat().st_mtime_ns)
    prepared = dict(dataset='imagechd',manifest=dict(manifest,cases=rows),technical=dict(roi_xyz=None),
        plan=dict(transpose_forward=[2,1,0],configurations={'3d_fullres':{'spacing':rows[0]['spacing_xyz'][::-1]}}))
    config = dict(model='q_route1',pretrained=None,training=dict(patch=[128]*3,local_size=128,batch=4),
                  resources=dict(DEFAULTS['resources'],device='cuda'),execution=dict(gpu_count=2,share=False))
    records = case_estimates(config,prepared,'local')
    profile = memory_profile(config,prepared,'local',[2,2],records)
    payload = dict(requested=config['execution'],resolved=config['resources'],
                   applied=dict(world=2,shares=[2,2],supply=dict(profile=profile)),threads_per_rank=1)
    old_store = historical('src/chd_segmentation/artifacts/store.py','chd_segmentation.artifacts._prior_store',args.baseline)
    old_cache = historical('src/chd_segmentation/models/q_route1/local_cache.py','chd_segmentation.models.q_route1._prior_cache',args.baseline)
    legacy = deepcopy(payload)
    cases = []
    for row,old_row in zip(records,legacy['applied']['supply']['profile']['records']):
        shape = np.asarray(row['working_shape'],dtype=np.int64)
        old,new = old_cache.disk_plan(shape,128),disk_plan(shape,128)
        assert isinstance(old['peak_bytes'],np.integer)
        assert type(new['peak_bytes']) is int and new['peak_bytes']==int(old['peak_bytes'])
        old_row['local_disk_bytes'] = old['peak_bytes']
        cases.append(dict(case_id=row['case_id'],working_shape=row['working_shape'],
                          previous_type=type(old['peak_bytes']).__name__,new_type=type(new['peak_bytes']).__name__,
                          peak_bytes=new['peak_bytes']))
    target = root/'resources.json'
    old_store.write_json(target,payload)
    original = target.read_bytes()
    with TestCase().assertRaisesRegex(TypeError,'int64'):
        old_store.write_json(target,legacy)
    assert target.read_bytes()==original
    write_json(target,legacy)
    assert read_json(target)==json.loads(json_dumps(payload))
    console = io.StringIO()
    with redirect_stdout(console):
        event(root/'events','resource_record_verified',allocation=legacy,scalar=np.int64(2**60+1))
    event_record = json.loads(console.getvalue())
    assert event_record['scalar']==2**60+1
    assert json.loads((root/'events/events.jsonl').read_text(encoding='utf-8'))==event_record
    scalar_record = {np.int64(7):[np.uint64(2**64-1),np.int64(-9),np.float32(.125),np.float64(.25),np.bool_(True)]}
    write_json(root/'scalars.json',scalar_record)
    assert read_json(root/'scalars.json')=={'7':[2**64-1,-9,.125,.25,True]}
    rejected = []
    for label,value,error in [('nan',np.float32(np.nan),ValueError),('infinity',np.float64(np.inf),ValueError),
                              ('array',np.arange(2),TypeError),('complex',np.complex64(1j),TypeError)]:
        original = target.read_bytes()
        with TestCase().assertRaises(error):
            write_json(target,dict(value=value))
        assert target.read_bytes()==original
        with TestCase().assertRaises(error):
            json_dumps(dict(value=value),allow_nan=False)
        rejected.append(label)
    assert digest(payload)==old_store.digest(payload)
    assert json_dumps(payload,ensure_ascii=False,indent=2,allow_nan=False)==json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False)
    checked_console = []
    for module in (cli,models_cli):
        source = Path(module.__file__).read_text(encoding='utf-8')
        calls = [node for node in ast.walk(ast.parse(source)) if isinstance(node,ast.Call)
                 and isinstance(node.func,ast.Name) and node.func.id=='json_dumps'
                 and isinstance(node.args[0],ast.Name) and node.args[0].id=='result']
        assert calls
        for node in calls:
            code = compile(ast.Expression(node),str(module.__file__),'eval')
            assert json.loads(eval(code,dict(module.__dict__,result=legacy)))==json.loads(json_dumps(payload))
        checked_console.append(module.__name__)
    for name,info in headers.items():
        path = Path(name)
        assert path.stat().st_size==info['bytes'] and path.stat().st_mtime_ns==info['mtime_ns']
        assert hashlib.sha256(nib.load(path).header.binaryblock).hexdigest()==info['header_sha256']
    files = [path for path in root.rglob('*') if path.is_file()]
    assert len(files)<=420 and sum(path.stat().st_size for path in files)<=8*2**20
    rss = psutil.Process().memory_info()
    report = dict(date='2026-11-30',model='模型未提供',identity='先心代码助手1-2',state='passed',
        seconds=perf_counter()-began,cases=cases,headers=headers,original_headers_unchanged=True,
        old_resources_save_reproduced=True,resource_save_and_event_passed=True,
        digest_and_native_json_bytes_unchanged=True,checked_console_expressions=checked_console,
        rejected_types=rejected,optimizer_updates=0,model_forwards=0,
        peak_process_rss_bytes=getattr(rss,'peak_wset',None),peak_vram_bytes=None,
        files=[dict(path=str(path),bytes=path.stat().st_size) for path in files],
        artifact_files=len(files),artifact_bytes=sum(path.stat().st_size for path in files),
        scope='两例真实头信息及资源预算；实际JSON/JSONL与控制台出口表达式；未申请服务器显卡、未运行完整训练CLI')
    write_json(args.report,report)
    print(json.dumps({key:report[key] for key in ('state','seconds','artifact_files','artifact_bytes','optimizer_updates')}))


if __name__=='__main__':
    main()
