from copy import deepcopy

# 2026-12-05；模型未提供；先心代码助手5；固定ImageCHD公开专用loader与强度来源。
AUTHOR_LPS_HU = 'imagechd_author_lps_hu'
SOURCE_CONTRACT = dict(
    version='imagechd-author-lps-hu-v1', array_orientation='LPS',
    input_domain='nifti_reader_scaled_hu_plus_1024', hu_offset=-1024, previous_hu_correction=False,
    expected_nifti_scaling=dict(slope=1.0, inter=0.0),
    direction_loader=dict(
        url='https://github.com/Maitri-Labs-Amrita/CHD-Bench/blob/da9690f4067855a376c022fee543bd36dfb49cfe/src/chd_client/task/imagechd.py',
        revision='da9690f4067855a376c022fee543bd36dfb49cfe',
        sha256='d65850204d251a0b4133ec8cdb142eebde28ff3c40b2dfc09f2dedd368455aa4'),
    intensity_reference=dict(
        url='https://github.com/Project-MONAI/rsna-2026-workshop/blob/5cf2c9818e0e885be0eb9a16b0e174ddf0321800/lab_prep/README.md',
        revision='5cf2c9818e0e885be0eb9a16b0e174ddf0321800',
        sha256='737d3db50eb76fe111a1d439e324263307876b8cac9e4b146beb4d5cc73b8ab7'),
    local_direction_contract_sha256='9439f8eb571905ffac1d14de95f09fa25eff94da2efb00a00d4c80783d903f27',
)


def imagechd_source_contract():
    return deepcopy(SOURCE_CONTRACT)


def validate_imagechd_source_contract(contract):
    if contract != SOURCE_CONTRACT:
        raise ValueError('ImageCHD需要明确的固定LPS/原始域一次HU校正来源合同')
    return contract
