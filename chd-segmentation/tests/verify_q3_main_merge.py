# 2026-11-29｜GPT-6｜代码助手2｜限定Q3文件的Git对象整合与公共实现核对。
import argparse
import ast
from copy import deepcopy
from datetime import datetime,timezone,timedelta
import io
import json
import re
import subprocess
import tarfile
from time import perf_counter
import tomllib


PREFIX = 'chd-segmentation/'
DATE = datetime.now(timezone(timedelta(hours=8))).date().isoformat()
FILES = (
    'docs/2026-11-30_GPT-6_代码助手2_反重力审查处理.md',
    'tests/verify_q3_review_components_real.py',
    'docs/2026-11-30_GPT-6_代码助手2_统一预处理坐标适配.md',
    'tests/verify_q3_working_geometry_real.py',
    'docs/2026-11-30_GPT-6_代码助手2_CPU压缩准备实施计划.md',
    'docs/2026-11-30_GPT-6_代码助手2_CPU压缩准备与训练.md',
    'tests/verify_q3_prepared_component.py','tests/check_windows_inventory.py','tests/run_q3_case_entry.py',
    'src/chd_segmentation/models/contracts.py',
    'tests/verify_q3_imagechd_real.py','docs/2026-11-30_GPT-6_代码助手2_ImageCHD-L1实施计划.md',
    'docs/2026-11-30_GPT-6_代码助手2_ImageCHD-L1服务器命令.md',
    'tests/verify_q3_main_merge.py','src/chd_segmentation/models/prediction.py',
    'src/chd_segmentation/models_cli.py')


def git(*args,input=None):
    return subprocess.run(['git','-c','core.quotepath=false',*args],input=input,check=True,
                          capture_output=True).stdout


def entries(ref,recursive=False):
    args = ['ls-tree','-z','--format=%(objectmode) %(objectname) %(path)']
    if recursive:
        args.append('-r')
    return {path.decode('utf-8'):(mode.decode(),sha.decode()) for row in git(*args,ref).split(b'\0') if row
            for mode,sha,path in [row.split(b' ',2)]}


def selected(source):
    return sorted(set(FILES)|{p for p in source if p.startswith('src/chd_segmentation/models/q3/') and p.endswith('.py')})


def tree(values):
    folders,files = {},[]
    for path,(mode,sha) in values.items():
        parts = path.split('/',1)
        if len(parts)==1:
            files.append((parts[0],mode,sha))
        else:
            folders.setdefault(parts[0],{})[parts[1]] = mode,sha
    files += [(name,'040000',tree(children)) for name,children in folders.items()]
    payload = b''.join(f'{mode} {"tree" if mode=="040000" else "blob"} {sha}\t{name}\0'.encode('utf-8')
                       for name,mode,sha in sorted(files))
    return git('mktree','-z','--missing',input=payload).decode().strip()


def build(base,source):
    original,own = entries(base,True),entries(source,True)
    names = selected(own)
    if any(p not in own or own[p][0] not in ('100644','100755') for p in names):
        raise ValueError('发布文件缺失或模式无效')
    combined = {p.removeprefix(PREFIX):v for p,v in original.items() if p.startswith(PREFIX)}
    combined.update({p:own[p] for p in names})
    roots = entries(base)
    roots['chd-segmentation'] = '040000',tree(combined)
    root = tree(roots)
    commit = git('-c','user.name=Codex','-c','user.email=codex@local','commit-tree',root,'-p',base,'-m',
        'Integrate Q-3-A L1 with current shared runtime', '-m',
        f'{DATE} | GPT-6 | code assistant2\nSource: {source}\nBase: {base}\n'
        'Preserve current ordinary Q, SAM3 and MedSAM3 implementations. Local component evidence only.').decode().strip()
    return commit


def texts(ref):
    with tarfile.open(fileobj=io.BytesIO(git('archive','--format=tar',ref+':chd-segmentation')),mode='r:') as archive:
        return {m.name:archive.extractfile(m).read() for m in archive.getmembers() if m.isfile()}


def functions(data,path,owner=None):
    module = ast.parse(data[path],filename=path)
    body = next(n for n in module.body if isinstance(n,ast.ClassDef) and n.name==owner).body if owner else module.body
    return {n.name:n for n in body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))}


def same(a,b):
    return ast.dump(a,include_attributes=False)==ast.dump(b,include_attributes=False)


def verify(base,candidate,source):
    old,new,own = entries(base,True),entries(candidate,True),entries(source,True)
    allowed = {PREFIX+p for p in selected(own)}
    changed = {p for p in old.keys()|new.keys() if old.get(p)!=new.get(p)}
    assert changed<=allowed and all(p in new for p in changed)
    assert git('rev-list','--parents','-n','1',candidate).decode().split()[1:]==[base]
    assert all(new[PREFIX+p]==own[p] for p in selected(own))
    before,after = texts(base),texts(candidate)
    parsed = {p:ast.parse(v,filename=p) for p,v in after.items() if p.endswith('.py')}
    for p,v in parsed.items():
        compile(v,p,'exec')
    modules = {p.removeprefix('src/').removesuffix('.py').replace('/','.') for p in parsed if p.startswith('src/')}
    modules |= {p.removesuffix('.__init__') for p in modules if p.endswith('.__init__')}
    missing = []
    for path,module in parsed.items():
        if not path.startswith('src/'):
            continue
        package = path.removeprefix('src/').split('/')[:-1]
        for n in ast.walk(module):
            if isinstance(n,ast.ImportFrom) and n.level:
                full = '.'.join(package[:len(package)-n.level+1]+(n.module.split('.') if n.module else []))
                if full not in modules:
                    missing.append((path,full))
    assert not missing,missing
    path = 'src/chd_segmentation/models/q3/space.py'
    a,b = functions(before,path),functions(after,path)
    original,revised = deepcopy(a['source_affine_mm']),deepcopy(b['source_affine_mm'])
    if len(revised.body[0].orelse)==4 and len(original.body[0].orelse)==2:
        units = revised.body[0].orelse[0].value
        revised.body[0].orelse = revised.body[0].orelse[2:]
        revised.body[0].orelse[-1].value.value = units
    assert same(original,revised)
    if 'source_index_affine' not in a:
        assert [ast.dump(n,include_attributes=False) for n in a['patient_affine'].body[:-3]]==[
            ast.dump(n,include_attributes=False) for n in b['source_index_affine'].body[:-1]]
        assert [ast.dump(n,include_attributes=False) for n in a['patient_affine'].body[-2:]]==[
            ast.dump(n,include_attributes=False) for n in b['patient_affine'].body[-2:]]
    # 普通Q的主体与main相同，仅将两个定位器构造点接至可覆盖工厂。
    path = 'src/chd_segmentation/models/q_route1/adapter.py'
    a,b = functions(before,path,'QAdapter'),functions(after,path,'QAdapter')
    assert set(b)==set(a)|{'localizer_model'}
    for name in a:
        value = deepcopy(b[name])
        if name=='__init__' and 'localizer_model' not in a:
            for n in ast.walk(value):
                if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='localizer_model':
                    n.func = ast.Name(id='Localizer',ctx=ast.Load())
        assert same(a[name],value),('ordinary_q_changed',name)
    path = 'src/chd_segmentation/models/q_route1/geometry.py'
    assert same(functions(before,path)['crop_local_input'],functions(after,path)['crop_local_input'])
    # 窗口供数、前向、OOM接口及计时保持main，L1只选择归一化分块顺序。
    path = 'src/chd_segmentation/prediction/blocks.py'
    a,b = functions(before,path),functions(after,path)
    assert same(a['window_inputs'],b['window_inputs'])
    values = [deepcopy(v['window_probabilities']) for v in (a,b)]
    for value in values:
        value.body = [n for n in value.body if not (
            isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ('sequential','sections') for t in n.targets)
            or isinstance(n,ast.If) and isinstance(n.test,ast.Name) and n.test.id=='sequential')]
        for n in value.body:
            if isinstance(n,ast.For) and isinstance(n.iter,ast.Call) and isinstance(n.iter.func,ast.Name) and n.iter.func.id=='enumerate':
                n.iter.args[0] = ast.Call(func=ast.Name(id='tiles',ctx=ast.Load()),args=[ast.Name(id='padded',ctx=ast.Load()),
                    ast.Name(id='voxels',ctx=ast.Load())],keywords=[])
    assert same(*values),'shared_window_changed'
    path = 'src/chd_segmentation/artifacts/cache.py'
    a,b = functions(before,path),functions(after,path)
    assert all(name in b and same(fn,b[name]) for name,fn in a.items())
    protected = ('src/chd_segmentation/models/workflow.py','src/chd_segmentation/acceleration/','src/chd_segmentation/models/q_route1/',
        'src/chd_segmentation/artifacts/store.py','src/chd_segmentation/observability/','src/chd_segmentation/cli.py',
        'src/chd_segmentation/models/medsam3/',
        'src/chd_segmentation/models/sam3/','src/chd_segmentation/models/q_route1/preparation.py',
        'src/chd_segmentation/models/q_route1/training_retry.py','src/chd_segmentation/models/q_route1/local_inputs.py',
        'src/chd_segmentation/models/q_route1/local_cache.py','src/chd_segmentation/prediction/frozen_windows.py')
    assert all(before[p]==after[p] for p in before if p.startswith(protected))
    configuration = tomllib.loads(after['pyproject.toml'].decode('utf-8'))
    assert 'blosc2>=3.0' in configuration['project']['dependencies']
    assert 'ijson==3.4.0.post0' in configuration['project']['dependencies']
    assert configuration['tool']['setuptools']['package-data']['chd_segmentation.models.medsam3']==['legacy_resume.json']
    for p in changed:
        value = after[p.removeprefix(PREFIX)]
        assert not re.search(rb'[A-Za-z]:[/\\]projects|CHD_[0-9a-f]{16}',value),('private_path_or_case',p)
    return dict(date=DATE,model='GPT-6',identity='代码助手2',base=base,source=source,candidate=candidate,
        checked_at_utc=datetime.now(timezone.utc).isoformat(),python_files=len(parsed),changed_files=sorted(changed),
        other_projects_unchanged=True,ordinary_q_methods_preserved=True,shared_window_preserved=True,
        main_acceleration_preserved=True,models_loaded=0,training_updates=0,
        scope='两份真实Git源码树；语法、依赖、公共函数AST与文件清单，未运行模型或CLI整链')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base',required=True)
    parser.add_argument('--source',required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--candidate')
    action.add_argument('--build',action='store_true')
    args = parser.parse_args()
    args.base = git('rev-parse',args.base).decode().strip()
    args.source = git('rev-parse',args.source).decode().strip()
    began = perf_counter()
    candidate = build(args.base,args.source) if args.build else args.candidate
    result = verify(args.base,candidate,args.source)
    result['seconds'] = perf_counter()-began
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
