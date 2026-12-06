# 2026-12-02，模型未提供，代码助手3：原生读取器空间的逐文字目标冻结导出。
from pathlib import Path

from ...artifacts.store import digest, file_digest, json_data, require_output, write_json
from . import PROTOCOL
from ...datasets.manifest import LABELS


def freeze_prediction(native_result, case, *, output, work_root, protected, model_identity, recipe):
    native_result = json_data(native_result)
    root = require_output(output, work_root, [case['image'], *protected, Path(__file__).parents[4]])
    expected_reader = 'ImageCHDAuthorReader' if 'source_contract' in case else 'NibabelIOWithReorient'
    if not model_identity or not recipe or native_result['reader'] != expected_reader:
        raise ValueError('冻结导出需要固定模型、推断配方和作者读取器结果')
    if len(native_result['masks']) != len(case['targets']):
        raise ValueError('作者预测输出与文字目标数量不同')
    records = []
    for target, result in zip(case['targets'], native_result['masks']):
        path = Path(result['path']).resolve(strict=True)
        if path.parent != root or path.name != f'class-{target["class_id"]:02d}.nii.gz':
            raise ValueError('作者预测输出不属于本病例目标文件')
        if path.stat().st_size != result['bytes'] or tuple(result['shape']) != tuple(native_result['input_shape']):
            raise ValueError('作者预测文件大小或恢复网格不一致')
        if file_digest(path) != result['sha256']:
            raise ValueError('实际二值NIfTI内容与作者写出摘要不一致')
        records.append(dict(target, file=path.name, bytes=result['bytes'], sha256=result['sha256'],
                            shape=result['shape'], affine=result['affine'],
                            binary_values=result['binary_values'], foreground_voxels=result['foreground_voxels']))
    receipt = dict(protocol=PROTOCOL, case_id=case['case_id'], patient=case['patient'],
                   patient_namespace=case['patient_namespace'], source_role=case['role'],
                   input_sha256=native_result['input_sha256'], model_identity=model_identity,
                   recipe=recipe, geometry_policy=case['geometry_policy'], geometry_evidence=case['geometry_source'],
                   author_spacing_xyz=case['spacing_xyz'], spacing_evidence=case['spacing_evidence'],
                   physical_registration_verified=False,
                   intensity_evidence=case['intensity_source'], input_shape=native_result['input_shape'],
                   input_affine=native_result['input_affine'], output_space='input_ct_grid_via_author_props',
                   native_tensor_shape=native_result['tensor_shape'], native_tensor_axes=native_result['tensor_axes'],
                   spatial_coverage=native_result['coverage'], inference_policy=native_result['inference_policy'],
                   sliding_windows=native_result['sliding_windows'],
                   targets=records, truth_voxels_read=False, fusion='independent_binary_targets',
                   query_coverage=dict(exported=len(records), dataset_foreground_classes=len(LABELS[case['dataset']])-1,
                       complete_class_set={item['class_id'] for item in records} == set(range(1,len(LABELS[case['dataset']]))),
                       unlisted_structures='unassessed', agent_input_validated=False),
                   restoration_and_hashes_by='hc06.native_predict.predict_native_nifti')
    receipt['identity'] = digest(receipt)
    if case.get('dataset') == 'imagechd':
        receipt.update(split_unit='case', patient_level_verified=False)
        if 'source_contract' in case:
            receipt['source_contract'] = case['source_contract']
            receipt['actual_source_geometry'] = native_result['inference_policy']['source_geometry']
        if 'technical_source' in case:
            receipt['technical_source'] = case['technical_source']
            receipt['input_extent'] = 'source_array_roi'
        receipt['identity'] = digest({key:value for key,value in receipt.items() if key != 'identity'})
    write_json(root/'prediction.json', receipt)
    return receipt
