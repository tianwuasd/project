import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path


# 2026-12-17｜STUNet本机工程代码助手：作者间距和原始reader域分别记录，不改CT。
DOMAIN = 'nifti_reader_scaled_hu_plus_1024'
NATIVE = 'stunet-native-hu-v1'
NATIVE_XY = 'stunet-native-hu-xy-v2'
XY_TRANSFORM = 'native-LPS-flip-XY-to-RAS-HU-plus1024-restore-XY-to-LPS-v1'
HU = 'nifti_reader_scaled_hu'


# 2026-12-24 科研助手1-2。局部数据和它在整图上的位置同时翻转。
def xy_block(tile, part, shape):
    if len(shape) != 3 or len(part) != 3 or any(
            p.step not in (None, 1) or not 0 <= p.start < p.stop <= n
            for p, n in zip(part, shape)) or tile.shape != tuple(p.stop-p.start for p in part):
        raise ValueError('分块范围与原图不符')
    dest = tuple(slice(n-p.stop, n-p.start) for p, n in zip(part[:2], shape[:2]))
    return tile[::-1, ::-1, :], (*dest, part[2])


def xy_affine(affine, shape):
    import nibabel as nib
    import numpy as np
    if nib.aff2axcodes(affine) != ('L', 'P', 'S'):
        raise ValueError('要求原始 LPS 体素轴')
    transform = np.diag([-1., -1., 1., 1.])
    transform[:2, 3] = np.array(shape[:2]) - 1
    result = affine @ transform
    if nib.aff2axcodes(result) != ('R', 'A', 'S') or not np.allclose(
            result @ transform, affine, rtol=0, atol=1e-7):
        raise ValueError('XY 翻转未通过原网格复核')
    return result


def original_labels(labels, shape):
    import numpy as np
    if labels.shape != tuple(shape) or labels.dtype != np.uint8:
        raise ValueError('尚未恢复完整网格或类别类型不符')
    restored = labels[::-1, ::-1, :]
    counts = np.zeros(11, dtype=np.int64)
    for start in range(0, shape[2], 8):
        part = restored[:, :, start:start+8]
        if part.max() > 10:
            raise ValueError('标签超出十类范围')
        counts += np.bincount(part.ravel(), minlength=11)
    if counts[1:].sum() == 0 or not counts[0]:
        raise ValueError('原网格标签缺少背景或前景')
    return restored, counts.tolist()


def native_rows(doc, root, selected):
    """只按明确的 HU 来源转换。相对路径完整保留，输出名由独立的 case_id 决定。"""
    from pathlib import PurePosixPath, PureWindowsPath
    import re
    xy = doc['protocol'] == NATIVE_XY
    if (doc['protocol'] not in (NATIVE, NATIVE_XY) or doc['input_dataset'] not in ('TAPVC', 'AAOCA')
            or doc.get('orientation_transform') != (XY_TRANSFORM if xy else None)
            or doc['reader_domain'] != HU or doc['previous_hu_correction'] is not False
            or doc['applied_intensity_offset'] != 1024
            or not isinstance(doc['source'], str) or not doc['source'].strip()
            or not isinstance(doc['cases'], list) or not selected):
        raise ValueError('需要明确的原始 NIfTI HU 来源，禁止对已偏移数据再次加 1024')
    root = root.resolve(strict=True)
    if not root.is_dir() or (xy and root.name != doc['input_dataset']):
        raise ValueError('原图根目录无效')
    rows, paths, names = {}, set(), set()
    for item in doc['cases']:
        name, rel = item['case_id'], item['image']
        path = PurePosixPath(rel)
        if (not re.fullmatch(r'[A-Za-z0-9_]+', name) or name.casefold() in names
                or (xy and name != doc['input_dataset']+'_'+item['image_sha256'][:12])
                or rel.casefold() in paths or path.is_absolute() or PureWindowsPath(rel).drive
                or str(path) != rel or '..' in path.parts or '\\' in rel or ':' in rel
                or not rel.endswith(('.nii.gz', '.nii')) or item['geometry_policy'] != 'native_lps'
                or not re.fullmatch('[0-9a-fA-F]{64}', item['image_sha256'])
                or 'native_xy' in item or type(item['image_bytes']) is not int or item['image_bytes'] <= 0):
            raise ValueError('原图相对路径、独立编号、几何策略或文件凭据无效')
        names.add(name.casefold())
        paths.add(rel.casefold())
        if name not in selected:
            continue
        image = root / path
        if (any(part.is_symlink() for part in (image, *image.parents) if part.is_relative_to(root))
                or image.resolve(strict=True) != image or not image.is_file()
                or image.stat().st_size != item['image_bytes']):
            raise ValueError('影像越界、不是普通文件或大小不符')
        rows[name] = dict(item, image=str(image), relative_image=rel,
                          image_sha256=item['image_sha256'].lower())
        if xy:
            rows[name]['native_xy'] = True
    if set(rows) != set(selected):
        raise ValueError('缺少指定原图')
    return rows


def native_header(image, row):
    """nibabel 仿射为 RAS 世界坐标。只接受体素轴 L/P/S，不翻转数据或重写原图。"""
    import nibabel as nib
    import numpy as np
    a = image.affine
    spacing = np.asarray(row['spacing_xyz'], dtype=float)
    if (len(image.shape) != 3 or min(image.shape) < 1 or list(image.shape) != row['shape_xyz']
            or not np.isfinite(a).all() or not np.array_equal(a, row['affine'])
            or spacing.shape != (3,) or not np.isfinite(spacing).all() or not (spacing > 0).all()
            or not np.allclose(spacing, image.header.get_zooms(), rtol=1e-5, atol=1e-6)
            or not np.allclose(spacing, nib.affines.voxel_sizes(a), rtol=1e-5, atol=1e-6)
            or nib.aff2axcodes(a) != ('L', 'P', 'S')
            or list(image.header.get_xyzt_units()) != row['source_units']
            or row['source_units'][0] != 'mm'
            or image.dataobj.slope != row['reader_slope'] or image.dataobj.inter != row['reader_inter']
            or not math.isfinite(image.dataobj.slope) or image.dataobj.slope <= 0
            or not math.isfinite(image.dataobj.inter)
            or image.get_data_dtype().kind not in 'iuf'):
        raise ValueError('原图网格、间距、LPS 方向、reader 缩放或单位不符')
    axes = a[:3, :3] / spacing
    if not np.allclose(axes.T @ axes, np.eye(3), rtol=0, atol=1e-4):
        raise ValueError('原图方向存在剪切，不能直接套用正交间距')
    q, qc = image.get_qform(coded=True)
    s, sc = image.get_sform(coded=True)
    if not (qc or sc) or (qc and sc and not np.allclose(q, s, rtol=1e-5, atol=1e-3)):
        raise ValueError('缺少方向依据或 qform 与 sform 不一致')


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def evidence_cases(path):
    text = path.read_text(encoding='utf-8-sig')
    if path.suffix == '.txt':
        header, text = text.split('\n', 1)
        request = json.loads(header)
        if request.get('action') != 'read' or not request.get('target', '').endswith('/finetuned-test/summary.json'):
            raise ValueError('文本证据缺少原只读请求记录')
    record = json.loads(text)
    return {row['case_id']: row['prediction'] for row in record['cases']}


def local_archive_cases(path):
    record = json.loads(path.read_text(encoding='utf-8-sig'))
    rows = record['completed']
    cases = {row['case_id']: row for row in rows}
    if (record['status'] != 'completed' or len(cases) != len(rows) or
            set(cases) != set(record['requested_cases'])):
        raise ValueError('本机110例归档缺少完整的真实完成名单')
    return cases


def validate_local_witness(prior, name, image_path, image, image_hash, spacing, evidence_path, evidence_hash):
    source = prior['input']
    if prior['status'] != 'completed' or prior['training_updates'] != 0:
        raise ValueError('本机逐例证据未记录完成的独立预测')
    if (prior['case_id'] != name or Path(source['source_image']).resolve(strict=True) != image_path or
            source['sha256']['image'] != image_hash or source['native_shape'] != list(image.shape) or
            source['original_affine'] != image.affine.tolist()):
        raise ValueError('本机既有逐例证据与真实影像内容或几何不同')
    if (source['hu_offset'] != -1024 or source['stored_min'] - 1024 != source['hu_min'] or
            source['stored_max'] - 1024 != source['hu_max']):
        raise ValueError('本机归档没有实际reader值到HU的明确对应')
    virtual = source['corrected_ijk_to_ras']
    xyz = spacing[name]['spacing_xyz']
    expected_direction = [[-1., 0., 0.], [0., -1., 0.], [0., 0., 1.]]
    for j in range(3):
        norm = math.sqrt(sum(float(virtual[i][j]) ** 2 for i in range(3)))
        if abs(norm - xyz[j]) > 1e-8 or abs(source['spacing_xyz_mm'][j] - xyz[j]) > 1e-8:
            raise ValueError('本机归档与作者表间距不同')
        if any(abs(float(virtual[i][j]) / norm - expected_direction[i][j]) > 1e-8 for i in range(3)):
            raise ValueError('本机归档方向不符合原ImageCHD LPS合同')
    return dict(reader_domain=DOMAIN, kind='existing_local_voxtell_case_input',
                record_path=str(evidence_path), record_sha256=evidence_hash,
                input_record_sha256=hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest(),
                recorded_reader_min=source['stored_min'], recorded_reader_max=source['stored_max'],
                recorded_hu_offset=source['hu_offset'], matched_fields=['source_image', 'image_sha256',
                    'native_shape', 'original_affine', 'spacing_xyz', 'LPS_direction', 'reader_to_hu_relation'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--excel', type=Path, required=True)
    parser.add_argument('--intensity-evidence', type=Path, required=True)
    parser.add_argument('--local-voxtell-archive', type=Path,
                        help='明确指定既有110例本机运行记录，核对原33例以外的真实逐例输入证据')
    parser.add_argument('--reader-domain', choices=[DOMAIN], required=True)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument('--case', action='append')
    selection.add_argument('--all-images', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('输入合同已存在，拒绝覆盖')
    import nibabel as nib
    from openpyxl import load_workbook

    raw = args.raw.resolve(strict=True)
    if args.all_images:
        args.case = sorted(path.name.removesuffix('_image.nii.gz') for path in raw.glob('ct_*_image.nii.gz'))
        if not args.case:
            raise ValueError('指定原图目录没有实际ImageCHD影像')
    if len(set(args.case)) != len(args.case):
        raise ValueError('病例重复')
    evidence = args.intensity_evidence.resolve(strict=True)
    archived = evidence_cases(evidence)
    local_path = args.local_voxtell_archive.resolve(strict=True) if args.local_voxtell_archive is not None else None
    local_cases = local_archive_cases(local_path) if local_path is not None else {}
    local_hash = sha256(local_path) if local_path is not None else None
    excel_hash = sha256(args.excel)
    workbook = load_workbook(args.excel, read_only=True, data_only=False)
    spacing = {}
    for number, cells in enumerate(workbook.worksheets[0].iter_rows(), 1):
        if not any(cell.value is not None for cell in cells):
            continue
        if len(cells) < 13 or [str(cells[i].value).strip() for i in (0, 8, 11)] != ['idx', 'PixelSpacing', 'calculate_z_thick']:
            raise ValueError('作者间距表字段不符，行号=' + str(number))
        values = [cells[i] for i in (1, 9, 10, 12)]
        if any(cell.data_type == 'f' for cell in values):
            raise ValueError('作者间距表不能使用公式')
        index = float(values[0].value)
        xyz = [float(cell.value) for cell in values[1:]]
        if not math.isfinite(index) or not index.is_integer() or index < 0 or any(not math.isfinite(x) or x <= 0 for x in xyz):
            raise ValueError('作者间距表数值无效')
        name = 'ct_' + str(1000 + int(index))
        if name in spacing:
            raise ValueError('作者间距表病例重复')
        spacing[name] = dict(spacing_xyz=xyz, excel_row=number)
    workbook.close()
    cases = []
    for name in args.case:
        if not name.startswith('ct_') or not name[3:].isdigit():
            raise ValueError('病例编号无效')
        image_path = (raw / (name + '_image.nii.gz')).resolve(strict=True)
        if image_path.parent != raw or image_path.is_symlink():
            raise ValueError('影像路径不属于批准的数据目录')
        image = nib.load(image_path)
        if len(image.shape) != 3 or image.dataobj.slope != 1 or image.dataobj.inter != 0:
            raise ValueError('原图尺寸或reader缩放不符合明确的HU+1024输入合同')
        image_hash = sha256(image_path)
        if name not in archived:
            if name not in local_cases:
                raise ValueError('病例没有明确指定的真实逐例强度来源：' + name)
            witness = validate_local_witness(local_cases[name], name, image_path, image, image_hash,
                                             spacing, local_path, local_hash)
            cases.append(dict(case_id=name, image=str(image_path), image_sha256=image_hash,
                              shape_xyz=list(image.shape), affine=image.affine.tolist(),
                              source_units=list(image.header.get_xyzt_units()),
                              reader_slope=float(image.dataobj.slope), reader_inter=float(image.dataobj.inter),
                              geometry_policy='matching_affine_author_spacing', archival_evidence=witness, **spacing[name]))
            continue
        prior = archived[name]
        geometry = prior['inference_policy']['source_geometry']
        contract = geometry['source_contract']
        spacing_source = json.loads(geometry['spacing_source'])
        virtual = geometry['virtual_ijk_to_ras']
        archived_spacing = [math.sqrt(sum(float(virtual[i][j]) ** 2 for i in range(3))) for j in range(3)]
        expected_direction = [[-1., 0., 0.], [0., -1., 0.], [0., 0., 1.]]
        if any(abs(archived_spacing[i] - spacing[name]['spacing_xyz'][i]) > 1e-8 for i in range(3)):
            raise ValueError('本机作者间距与真实归档几何数值不同')
        if any(abs(float(virtual[i][j]) / archived_spacing[j] - expected_direction[i][j]) > 1e-8
               for i in range(3) for j in range(3)):
            raise ValueError('归档LPS到RAS方向合同不同')
        if (contract['version'] != 'imagechd-author-lps-hu-v1' or contract['input_domain'] != DOMAIN or
                contract['array_orientation'] != 'LPS' or
                contract['previous_hu_correction'] is not False or contract['hu_offset'] != -1024 or
                contract['expected_nifti_scaling'] != dict(slope=1., inter=0.) or
                prior['input_sha256'] != image_hash or geometry['original_shape_xyz'] != list(image.shape) or
                geometry['original_affine'] != image.affine.tolist() or
                spacing_source['row'] != spacing[name]['excel_row']):
            raise ValueError('原HU+1024来源记录未绑定本病例文件、原图几何和作者间距表')
        cases.append(dict(case_id=name, image=str(image_path), image_sha256=image_hash,
                          shape_xyz=list(image.shape), affine=image.affine.tolist(),
                          source_units=list(image.header.get_xyzt_units()),
                          reader_slope=float(image.dataobj.slope), reader_inter=float(image.dataobj.inter),
                          geometry_policy='matching_affine_author_spacing',
                          archival_evidence=dict(reader_domain=contract['input_domain'],
                              contract_sha256=hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest(),
                              archived_excel_sha256=spacing_source['sha256'], current_excel_sha256=excel_hash,
                              archived_spacing_xyz=archived_spacing,
                              whole_excel_bytes_equal=spacing_source['sha256'] == excel_hash,
                              matched_fields=['image_sha256', 'shape_xyz', 'affine', 'reader_scaling',
                                              'reader_domain', 'excel_row', 'spacing_xyz', 'LPS_direction']),
                          **spacing[name]))
    record = dict(protocol='stunet-imagechd-local-input-v1', date=datetime.now().astimezone().isoformat(),
                  operator='STUNet本机工程代码助手', input_dataset='ImageCHD', reader_domain=args.reader_domain,
                  applied_intensity_offset=0, previous_hu_correction=False,
                  intensity_evidence=dict(path=str(evidence), sha256=sha256(evidence)),
                  spacing_evidence=dict(path=str(args.excel.resolve()), sha256=excel_hash), cases=cases)
    if local_path is not None:
        record['additional_intensity_evidence'] = dict(path=str(local_path), sha256=local_hash,
                                                      kind='existing_local_voxtell_110_case_run')
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(dict(cases=len(cases), output=str(args.output), reader_domain=args.reader_domain,
                          applied_intensity_offset=0), ensure_ascii=False))


if __name__ == '__main__':
    main()
