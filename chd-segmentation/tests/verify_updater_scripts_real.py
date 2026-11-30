import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from unittest import TestCase

import psutil


# 2026-11-30，模型未提供，先心代码助手1-2：真实Git更新与固定代码入口验证，零训练。
PROJECT = Path(__file__).resolve().parents[1]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def git(root, *args, data=None):
    return subprocess.run(['git','-C',str(root),'-c','user.name=Codex','-c','user.email=codex@local',
        '-c','core.hooksPath='+os.devnull,'-c','gc.auto=0',*args],input=data,
        stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True,timeout=60).stdout


def run(args):
    root = args.root.resolve()
    if root.exists():
        raise FileExistsError(root)
    root.mkdir(parents=True)
    (root/'.gitignore').write_text('*\n',encoding='utf-8')
    began, check = perf_counter(), TestCase()
    update = load(PROJECT/'update.py','updater_under_test')
    inventory = json.loads(args.inventory.read_text(encoding='utf-8'))
    actual = [row for row in inventory['tree'] if row['type']!='tree']
    assert not inventory['truncated']
    assert all(row['mode']=='100644' and row['type']=='blob' and update.allowed(row['path']) for row in actual)
    for name in ('scripts/check_q3_a.py','scripts/another_check.py','scripts/run.sh','scripts/run.ps1'):
        assert update.allowed(name)
    for name in ('../escape.py','/absolute.py','scripts/../escape.py','scripts\\escape.py','scripts/model.pt','data/patient.nii.gz'):
        assert not update.allowed(name)
    origin, target, course = root/'origin.git', root/'code', root/'course'
    origin.mkdir()
    git(origin,'init','--bare','--initial-branch=main','--template=')
    git(origin,'config','uploadpack.allowFilter','true')
    git(origin,'config','uploadpack.allowAnySHA1InWant','true')
    paths = ('.gitattributes','run.py','update.py','code_runtime.py','setup_env.py','pyproject.toml','src/chd_segmentation/__init__.py')
    payload = {name:(PROJECT/name).read_bytes() for name in paths}
    old_update = git(PROJECT,'show',args.baseline+':update.py')
    old_payload = dict(payload,**{'update.py':old_update})
    payload['scripts/check_q3_a.py'] = args.script.read_bytes()
    def commit(values,parent=None,mode='100644'):
        entries = {name:git(origin,'hash-object','-w','--stdin',data=value).decode().strip() for name,value in values.items()}
        def tree(prefix):
            children = {}
            for name,sha in entries.items():
                if name.startswith(prefix):
                    leaf,separator,_ = name[len(prefix):].partition('/')
                    children[leaf] = ('040000 tree '+tree(prefix+leaf+'/')) if separator else ((mode if name=='scripts/check_q3_a.py' else '100644')+' blob '+sha)
            body = b''.join((value+'\t'+name).encode()+b'\0' for name,value in sorted(children.items()))
            return git(origin,'mktree','-z',data=body).decode().strip()
        code_tree = tree('')
        main_tree = git(origin,'mktree',data=('040000 tree '+code_tree+'\tchd-segmentation\n').encode()).decode().strip()
        return git(origin,'commit-tree',main_tree,*(['-p',parent] if parent else []),data=b'Actual updater and Python script sources\n').decode().strip()
    first = commit(old_payload)
    second = commit(payload,first)
    git(origin,'update-ref','refs/heads/main',first)
    subprocess.run(['git','-c','init.templateDir=','clone','--no-checkout','--branch','main',str(origin),str(target)],
        stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True,timeout=60)
    repo = update.GitRepository(target,expected_urls={str(origin)})
    update.synchronize(repo,course,first,force=True)
    code = target/'chd-segmentation'
    protected = {course/'configs/local.json':b'{"preserve":true}\n',
                 course/'runs/local/latest.pt':b'Preservation sentinel; not a trained model\n',
                 target/'other-project/keep.txt':b'Other project preservation sentinel\n'}
    for path,value in protected.items():
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(value)
    before = {str(path):(hashlib.sha256(path.read_bytes()).hexdigest(),path.stat().st_mtime_ns) for path in protected}
    git(origin,'update-ref','refs/heads/main',second,first)
    git(target,'fetch','origin','main')
    bootstrap = git(target,'show','FETCH_HEAD:chd-segmentation/update.py')
    assert bootstrap==payload['update.py']
    help_result = subprocess.run([sys.executable,'-B','-','--help'],input=bootstrap,
        stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True,timeout=30)
    assert b'--force' in help_result.stdout
    old = load(code/'update.py','old_updater')
    with check.assertRaisesRegex(ValueError,'scripts/check_q3_a.py'):
        old.GitRepository(target,expected_urls={str(origin)}).inventory(second)
    (code/'run.py').write_bytes(b'Local tracked change\n')
    mark = perf_counter()
    result = update.synchronize(repo,course,second,force=True)
    update_seconds = perf_counter()-mark
    assert result['sha']==second and repo.remote_head()==second
    assert (code/'run.py').read_bytes()==payload['run.py']
    assert (code/'scripts/check_q3_a.py').read_bytes()==payload['scripts/check_q3_a.py']
    env = dict(os.environ,CHD_RUNTIME_DIR=str(course),PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1')
    env.pop('CHD_CODE_SNAPSHOT',None)
    mark = perf_counter()
    info = json.loads(subprocess.run([sys.executable,'-B',str(code/'run.py'),'--code-info'],env=env,
        stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True,timeout=30).stdout)
    snapshot_seconds = perf_counter()-mark
    assert info['sha']==second and not info['modified']
    assert (Path(info['code'])/'scripts/check_q3_a.py').read_bytes()==payload['scripts/check_q3_a.py']
    times = {name:(code/name).stat().st_mtime_ns for name in repo.inventory(second)}
    update.synchronize(repo,course,second,force=True)
    assert times=={name:(code/name).stat().st_mtime_ns for name in times}
    after = {str(path):(hashlib.sha256(path.read_bytes()).hexdigest(),path.stat().st_mtime_ns) for path in protected}
    assert before==after
    executable = commit(payload,second,mode='100755')
    link = commit(payload,second,mode='120000')
    git(target,'fetch','origin',executable,link)
    for revision in (executable,link):
        with check.assertRaises(ValueError):
            repo.inventory(revision)
    files = [path for path in root.rglob('*') if path.is_file()]
    total = sum(path.stat().st_size for path in files)
    assert len(files)<=120 and total<=8*2**20
    report = dict(date='2026-11-30',model='模型未提供',identity='先心代码助手1-2',state='passed',
        seconds=perf_counter()-began,update_seconds=update_seconds,snapshot_seconds=snapshot_seconds,
        audited_release_files=len(actual),release_path_rejections=0,old_failure_reproduced=True,
        git_stdin_updater_bootstrap=True,forced_update=True,repeat_update_unchanged=True,
        fixed_snapshot_script=True,protected_files_unchanged=True,protected_before=before,
        strict_file_modes_preserved=['100755 rejected','120000 rejected'],optimizer_updates=0,model_forwards=0,
        peak_rss_bytes=getattr(psutil.Process().memory_info(),'peak_wset',None),peak_vram_bytes=None,
        first_sha=first,second_sha=second,artifact_files=len(files),artifact_bytes=total,
        files=[dict(path=str(path),bytes=path.stat().st_size) for path in files],
        scope='两个本地Git仓库；真实更新器、真实发布脚本及固定代码入口；配置和检查点路径使用明确的保留哨兵，不加载模型')
    update.write_json(args.report,report)
    print(json.dumps({k:report[k] for k in ('state','seconds','audited_release_files','artifact_files','artifact_bytes')}))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--inventory',type=Path,required=True)
    parser.add_argument('--script',type=Path,required=True)
    parser.add_argument('--baseline',required=True)
    run(parser.parse_args())
