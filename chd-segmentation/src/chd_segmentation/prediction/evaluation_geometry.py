from pathlib import Path

import nibabel as nib
import numpy as np

from ..artifacts.store import file_digest
from ..datasets.manifest import load_manifest
from ..preprocessing.validation import validate_source_geometry


def evaluation_source_bindings(prepared, config, selection, *, boundary=None):
    legacy = [row for row,_ in selection if row.get('geometry_policy') == 'shared_index_excel' and
              any(not (row.get('sha256') or {}).get(kind) for kind in ('image','label'))]
    if not legacy:
        return {}
    path = Path(config['manifest']).resolve(strict=True)
    manifest_sha = file_digest(path,boundary=boundary)
    current = load_manifest(path,prepared['dataset'],prepared['scope'],allow_unassigned=True)
    if file_digest(path,boundary=boundary) != manifest_sha:
        raise ValueError('评价来源清单在读取期间发生变化')
    current_rows = {row['case_id']:row for row in current['cases']}
    bindings = {}
    for row in legacy:
        audited = current_rows.get(row['case_id'])
        if audited is None:
            raise ValueError('旧预测病例缺少当前原件清单的唯一来源记录')
        for key in ('geometry_policy','spacing_xyz','unknown_classes'):
            if row[key] != audited[key]:
                raise ValueError('旧预测与当前来源的科学字段不同：'+key)
        if row.get('ignore_label_ids',[]) != audited.get('ignore_label_ids',[]):
            raise ValueError('旧预测与当前来源的忽略标签规则不同')
        hashes,stamps,paths = {},{},{}
        for kind in ('image','label'):
            frozen = Path(row[kind]).resolve(strict=True)
            if frozen != Path(audited[kind]).resolve(strict=True):
                raise ValueError('旧预测与当前来源原件路径不同：'+kind)
            expected = (audited.get('sha256') or {}).get(kind)
            if (not isinstance(expected,str) or len(expected) != 64 or
                    any(value not in '0123456789abcdef' for value in expected)):
                raise ValueError('当前来源缺少有效的原文件SHA：'+kind)
            original = (row.get('sha256') or {}).get(kind)
            if original is not None and original != expected:
                raise ValueError('旧冻结SHA与当前来源清单不同：'+kind)
            before = frozen.stat()
            actual = file_digest(frozen,boundary=boundary)
            after = frozen.stat()
            if ((before.st_size,before.st_mtime_ns) != (after.st_size,after.st_mtime_ns) or actual != expected or
                    (audited.get('source_bytes') or {}).get(kind,after.st_size) != after.st_size):
                raise ValueError('当前来源的原文件大小/SHA不同或读取期间改变：'+kind)
            hashes[kind],stamps[kind],paths[kind] = actual,[after.st_size,after.st_mtime_ns],str(frozen)
        bindings[row['case_id']] = dict(protocol='legacy-path-source-audit-v1',case_id=row['case_id'],
            manifest=dict(path=str(path),sha256=manifest_sha),paths=paths,sha256=hashes,source_stamp=stamps,
            frozen_byte_sha256_recorded=False,historical_byte_equality_verified=False,
            binding='frozen_prediction_data_identity_and_paths_plus_current_audited_source')
    return bindings


def verify_evaluation_source_bindings(bindings, *, boundary=None):
    manifests = {proof['manifest']['path']:proof['manifest']['sha256'] for proof in bindings.values()}
    for path,expected in manifests.items():
        if file_digest(path,boundary=boundary) != expected:
            raise ValueError('评价期间来源清单发生变化')
    for proof in bindings.values():
        for kind,path in proof['paths'].items():
            stat = Path(path).stat()
            if [stat.st_size,stat.st_mtime_ns] != proof['source_stamp'][kind]:
                raise ValueError('评价期间已核原件发生变化：'+kind)


def require_evaluation_geometry(prediction, reference, reference_path, source, export_space, boundary,
                                source_binding=None):
    if len(prediction.shape) != 3 or len(reference.shape) != 3:
        raise ValueError('评价预测与标签必须是三维')
    if prediction.shape != reference.shape:
        raise ValueError('评价标签与预测原图尺寸不同')
    if source is None or source['geometry_policy'] == 'matching_affine_author_spacing':
        if not np.allclose(prediction.affine, reference.affine, rtol=0, atol=1e-5):
            raise ValueError('评价标签与预测空间不同：'
                             + str(dict(prediction_affine=prediction.affine.tolist(),
                                        reference_affine=reference.affine.tolist())))
        return dict(geometry_policy='matching_affine_author_spacing',alignment='matching_affine')
    if source['geometry_policy'] != 'shared_index_excel':
        raise ValueError('评价缺少已确认的空间对应规则')
    if Path(source['label']).resolve() != Path(reference_path).resolve():
        raise ValueError('评价标签路径与来源合同不同')
    fingerprints = source.get('sha256') or {}
    if source_binding is not None:
        if source_binding.get('protocol') != 'legacy-path-source-audit-v1' or source_binding.get('case_id') != source['case_id']:
            raise ValueError('旧评价来源证明不属于当前病例或协议')
        for kind in ('image','label'):
            path = Path(source[kind]).resolve(strict=True)
            stat = path.stat()
            if (str(path) != source_binding['paths'][kind] or
                    [stat.st_size,stat.st_mtime_ns] != source_binding['source_stamp'][kind] or
                    fingerprints.get(kind) not in (None,source_binding['sha256'][kind])):
                raise ValueError('旧评价原件在来源核验后发生变化或来源不同：'+kind)
        fingerprints = source_binding['sha256']
    for kind in ('image', 'label'):
        expected = fingerprints.get(kind)
        if not expected or source_binding is None and file_digest(source[kind], boundary=boundary) != expected:
            raise ValueError('共享索引评价的原始文件与冻结SHA不同：' + kind)
    image = nib.load(source['image'])
    delta = validate_source_geometry(image, reference, source['geometry_policy'])
    if prediction.shape != image.shape:
        raise ValueError('评价预测与原始CT网格尺寸不同')
    if export_space == 'source':
        expected_affine = image.affine
    elif export_space == 'working':
        spacing = np.asarray(source['spacing_xyz'], dtype=np.float32).astype(float)
        expected_affine = np.diag([*spacing, 1.])
    else:
        raise ValueError('评价预测未声明已支持的输出空间')
    if not np.allclose(prediction.affine, expected_affine, rtol=0, atol=1e-5):
        raise ValueError('评价预测不在已声明的原CT数组网格：'
                         + str(dict(export_space=export_space,prediction_affine=prediction.affine.tolist(),
                                    expected_affine=expected_affine.tolist())))
    return dict(geometry_policy='shared_index_excel',alignment='shared_voxel_index',
                export_space=export_space,source_reference_origin_delta=delta,
                source_sha256=fingerprints,source_binding=source_binding,source_affine=image.affine.tolist(),
                reference_affine=reference.affine.tolist(),prediction_affine=prediction.affine.tolist())
