import nibabel as nib
import numpy as np
from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient

from hc06.imagechd_contract import validate_imagechd_source_contract

# 2026-12-05；模型未提供；先心代码助手5；原作者reader基础上的可逆内存LPS/HU适配，无影像副本。
def reorient_reader_array(array, source_affine, target_affine):
    if array.ndim != 4:
        raise ValueError('读取器数组必须为[C,Z,Y,X]')
    ras = nib.orientations.axcodes2ornt('RAS')
    to_original = nib.orientations.ornt_transform(ras, nib.orientations.io_orientation(source_affine))
    to_target = nib.orientations.io_orientation(target_affine)
    channels = [nib.orientations.apply_orientation(
        nib.orientations.apply_orientation(channel.transpose(2, 1, 0), to_original), to_target).transpose(2, 1, 0)
        for channel in array]
    return np.stack(channels)


class ImageCHDAuthorReader(NibabelIOWithReorient):
    def __init__(self, *, spacing_xyz, spacing_source, source_contract):
        self.source_contract = validate_imagechd_source_contract(source_contract)
        self.spacing_xyz = list(spacing_xyz)
        self.spacing_source = spacing_source
        self.virtual_affine = np.diag([-spacing_xyz[0], -spacing_xyz[1], spacing_xyz[2], 1.0])
        self.base = NibabelIOWithReorient()

    def _read(self, path, *, label):
        source = nib.load(path)
        if len(source.shape) != 3 or not np.allclose(source.affine[:3, :3], np.eye(3), atol=1e-6, rtol=0):
            raise ValueError('ImageCHD原始占位头须为单位RAS轴矩阵')
        if not np.allclose(source.header.get_zooms(), [1, 1, 1], atol=1e-6, rtol=0):
            raise ValueError('ImageCHD原始占位spacing须为1×1×1')
        scaling = dict(slope=float(source.dataobj.slope), inter=float(source.dataobj.inter))
        if scaling != self.source_contract['expected_nifti_scaling']:
            raise ValueError('ImageCHD原件NIfTI缩放与已核原始域不同，禁止重复HU校正')
        data, props = self.base.read_images([str(path)])
        if not np.isfinite(data).all():
            raise ValueError('ImageCHD读取值存在非有限体素')
        minimum, maximum = float(data.min()), float(data.max())
        if label and (minimum < 0 or maximum > 255 or not np.equal(data, np.rint(data)).all()):
            raise ValueError('ImageCHD标注必须为原始0–255整数ID')
        if not label and (minimum < 0 or minimum - 1024 < -32768 or maximum - 1024 > 32767):
            raise ValueError('ImageCHD读取值不符合已核HU+1024原始域')
        data = reorient_reader_array(data, source.affine, self.virtual_affine)
        if not label:
            data -= 1024
        props['spacing'] = list(reversed(self.spacing_xyz))
        props['imagechd_author'] = dict(
            source_contract=self.source_contract, spacing_source=self.spacing_source,
            original_shape_xyz=list(source.shape), original_affine=source.affine.tolist(),
            original_header_spacing=list(source.header.get_zooms()), nifti_scaling=scaling,
            original_header_units=list(source.header.get_xyzt_units()),
            virtual_ijk_to_ras=self.virtual_affine.tolist(), local_origin_xyz=[0, 0, 0],
            array_orientation='LPS', returned_tensor_axes='C,reverse-of-RAS-spatial-order',
            reader_scaled_min=minimum, reader_scaled_max=maximum,
            hu_offset=(-1024 if not label else None), hu_correction_count=(1 if not label else 0),
            original_headers_modified=False, resampling=False, physical_registration_verified=False,
        )
        return data, props

    def read_images(self, image_fnames):
        if len(image_fnames) != 1:
            raise ValueError('ImageCHD原生入口只接受单通道CT')
        return self._read(image_fnames[0], label=False)

    def read_seg(self, seg_fname):
        return self._read(seg_fname, label=True)

    def write_seg(self, seg, output_fname, properties):
        source_affine = properties['nibabel_stuff']['original_affine']
        original_reader = reorient_reader_array(seg[None], self.virtual_affine, source_affine)[0]
        self.base.write_seg(original_reader, output_fname, properties)
