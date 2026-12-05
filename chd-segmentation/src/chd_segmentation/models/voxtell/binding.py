# 2026-12-03，模型未提供，代码助手3：原位清单仅在本批内存视图中绑定真实文件。
from copy import deepcopy
import os
from pathlib import Path


def bind_source_view(source, native, *, with_label):
    names = [case['case_id'] for case in native['cases']]
    original = {row['case_id']: row for row in source['cases']}
    if (not 1 <= len(names) <= 2 or len(set(names)) != len(names)
            or len(original) != len(source['cases']) or not set(names) <= set(original)):
        raise ValueError('原位绑定仅允许本批1至2个唯一冻结索引病例')
    kinds = ('image', 'label') if with_label else ('image',)
    declared = native.get('data_roots')
    if declared is None:
        if source.get('binding_required'):
            raise ValueError('未绑定来源必须显式提供本批data_roots')
        declared = {kind: source['data_root'] for kind in kinds}
    if not isinstance(declared, dict) or set(declared) - {'image', 'label'} or not set(kinds) <= set(declared):
        raise ValueError('data_roots须声明实际image及所需label目录')
    roots = {}
    for kind in declared:
        root = Path(declared[kind])
        if not root.is_absolute():
            raise ValueError('病例数据根必须使用绝对路径')
        root = root.resolve(strict=True)
        if not root.is_dir() or root.parent == root:
            raise ValueError('病例数据根必须为具体目录，不能声明整个盘')
        roots[kind] = root
    view = deepcopy({key: value for key, value in source.items() if key != 'cases'})
    view['cases'] = []
    for case in native['cases']:
        row = deepcopy(original[case['case_id']])
        for kind in kinds:
            path = Path(case[kind])
            if not path.is_absolute():
                raise ValueError('原生输入文件必须使用绝对路径')
            path = path.resolve(strict=True)
            if not path.is_file() or not path.is_relative_to(roots[kind]):
                raise ValueError('原生输入不属于该类已声明数据根：'+kind)
            if not source.get('binding_required'):
                previous = (Path(source['data_root'])/row[kind]).resolve(strict=True)
                if path != previous:
                    raise ValueError('已绑定输入文件与冻结原位路径不同：'+kind)
            aliases = {Path(row['preferred_files'][kind]).name, *row['file_aliases'][kind]}
            if path.name not in aliases or path.stat().st_size != row['source_bytes'][kind]:
                raise ValueError('实际文件别名或字节数与冻结记录不同：'+kind)
            if case[kind+'_sha256'] != row['sha256'][kind]:
                raise ValueError('原生输入摘要声明与冻结记录不同：'+kind)
            row[kind] = str(path)
        if not with_label:
            row['label'] = None
        view['cases'].append(row)
    view.update(data_root=os.path.commonpath([str(root) for root in roots.values()]), binding_required=False)
    return view, sorted({str(root) for root in roots.values()})
