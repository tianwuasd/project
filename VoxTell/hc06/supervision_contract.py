# 2026-12-03；模型未提供；先心代码助手5；无模型的覆盖模式与来源校验。
# 2026-12-05；模型未提供；先心代码助手5；忽略ID与正目标/可信负类保持互斥。
WHOLE_VOLUME = 'whole_volume_for_known_targets'
ANNOTATED_VOXELS = 'annotated_voxels_only'
ANNOTATED_RECIPE = 'ao5-la3-annotated-voxels-v1'


def validate_ignore_label_ids(ignore_label_ids, *, label_ids, supervision=None):
    if not isinstance(ignore_label_ids, (list, tuple)) or any(
            type(value) is not int or value <= 0 for value in ignore_label_ids):
        raise ValueError('ignore_label_ids必须为正整数列表，不能包含背景或padding')
    if len(set(ignore_label_ids)) != len(ignore_label_ids):
        raise ValueError('忽略标号不能重复')
    protected = set(label_ids)
    if supervision is not None:
        protected.update(supervision['negative_label_ids'])
    if protected.intersection(ignore_label_ids):
        raise ValueError('忽略标号不能包含监督目标或可信负标签')
    return tuple(ignore_label_ids)


def validate_annotation_coverage(label_ids, known, *, annotation_coverage,
                                 annotated_voxels=None):
    if len(label_ids) != len(known) or not label_ids or not any(known):
        raise ValueError('目标ID与已知性必须逐目标绑定，且至少一个目标已知')
    if any(type(value) is not bool for value in known):
        raise ValueError('known必须由来源明确的布尔状态组成')
    if annotation_coverage == WHOLE_VOLUME:
        if annotated_voxels is not None:
            raise ValueError('局部监督字段只能配合annotated_voxels_only')
        return None
    if annotation_coverage != ANNOTATED_VOXELS:
        raise ValueError('不支持该标注覆盖模式')
    if len(label_ids) != 1 or tuple(known) != (True,):
        raise ValueError('局部监督仅允许单个已知query')
    if not isinstance(annotated_voxels, dict):
        raise ValueError('局部监督必须提供显式正负标注与映射来源')
    positive = label_ids[0]
    negative = annotated_voxels['negative_label_ids']
    if type(positive) is not int or positive <= 0:
        raise ValueError('正标签必须是有效前景整数ID')
    if not isinstance(negative, (list, tuple)) or not negative:
        raise ValueError('必须明确可信负标签白名单')
    if any(type(value) is not int or value <= 0 for value in negative):
        raise ValueError('负标签不得包含0、未知或padding标记')
    if len(set(negative)) != len(negative) or positive in negative:
        raise ValueError('正负标签必须互斥，负标签不得重复')
    if positive != 5 or tuple(negative) != (3,) or annotated_voxels['recipe_id'] != ANNOTATED_RECIPE:
        raise ValueError('当前C1局部诊断只签发AO5正/LA3负配方')
    for key in ('positive_source', 'negative_source', 'mapping_source', 'mapping_version'):
        value = annotated_voxels[key]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f'局部监督缺少明确来源：{key}')
    if annotated_voxels['provider_dictionary_verified'] is not False:
        raise ValueError('当前仅用户工程映射，provider_dictionary_verified须明确为false')
    return dict(annotated_voxels)
