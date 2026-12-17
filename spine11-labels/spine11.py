# 2026-12-17 先心代码助手1-2：已核原图上的椎骨推理及心脏优先合并。
import argparse
import hashlib
import json
import os
from pathlib import Path


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser()
    for key in ('image','heart','output'):
        parser.add_argument('--'+key, required=True, type=Path)
    parser.add_argument('--image-sha256', required=True)
    parser.add_argument('--heart-sha256', required=True)
    parser.add_argument('--spacing-xyz', type=float, nargs=3, required=True)
    parser.add_argument('--geometry', choices=('imagechd-author-lps','chd1282-native'), required=True)
    parser.add_argument('--reader-domain', choices=('hu','hu-plus-1024'), required=True)
    parser.add_argument('--threads', required=True, type=int)
    parser.add_argument('--binary-spine', type=Path, help='同例原网格椎骨二值标签，提供时不调用模型')
    args = parser.parse_args()
    if (args.threads < 1 or args.threads > len(os.sched_getaffinity(0))
            or not args.output.name.endswith('.nii.gz') or os.path.lexists(args.output)):
        raise ValueError('需合法 CPU 额度及全新 .nii.gz 目标')
    if sha(args.image) != args.image_sha256 or sha(args.heart) != args.heart_sha256:
        raise ValueError('原图或十类标签与已核定的同例来源不同')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS'):
        os.environ[key] = '1'
    import numpy as np
    import nibabel as nib
    image = nib.load(args.image)
    spacing = np.array(args.spacing_xyz)
    if (len(image.shape) != 3 or not np.isfinite(spacing).all() or np.any(spacing <= 0)):
        raise ValueError('要求三维原图和经核定的毫米间距')
    if args.geometry == 'imagechd-author-lps':
        if args.reader_domain != 'hu-plus-1024' or (image.dataobj.slope, image.dataobj.inter) != (1.,0.):
            raise ValueError('ImageCHD 强度域或读取缩放与合同不符')
        affine = np.diag([-spacing[0], -spacing[1], spacing[2], 1.])
    else:
        affine = image.affine.copy()
        if (image.header.get_xyzt_units()[0] != 'mm' or not np.isfinite(affine).all()
                or not np.allclose(nib.affines.voxel_sizes(affine), spacing, atol=1e-5, rtol=0)):
            raise ValueError('需核实 CHD1282 原头方向、毫米单位和实际间距')

    def read_label(path, maximum):
        label = nib.load(path)
        if label.shape != image.shape or not np.allclose(label.affine, image.affine, atol=1e-5, rtol=0):
            raise ValueError('标签尺寸或方向与原图不一致')
        a = np.asanyarray(label.dataobj)
        if not np.isin(a, np.arange(maximum+1)).all():
            raise ValueError('标签包含未知类别')
        return a.astype(np.uint8)

    heart = read_label(args.heart, 10)
    if args.binary_spine:
        spine = read_label(args.binary_spine, 1).astype(bool)
    else:
        from importlib.metadata import version
        if version('TotalSegmentator') != '2.10.0':
            raise ValueError('椎骨模型入口要求 TotalSegmentator 2.10.0')
        import torch
        from totalsegmentator.map_to_binary import class_map
        from totalsegmentator.python_api import totalsegmentator
        torch.set_num_interop_threads(1)
        torch.set_num_threads(args.threads)
        names = [f'vertebrae_{prefix}{i}' for prefix,count in [('C',7),('T',12),('L',5),('S',1)]
                 for i in range(1,count+1)]
        ids = {v:k for k,v in class_map['total'].items()}
        selected = [ids[name] for name in names]
        if selected != list(range(50,25,-1)):
            raise ValueError('椎骨编号与固定版本不一致')
        hu = image.get_fdata(dtype=np.float32, caching='unchanged')
        if args.reader_domain == 'hu-plus-1024':
            hu -= 1024
        if not np.isfinite(hu).all():
            raise ValueError('原图包含非有限值')
        ct = nib.Nifti1Image(hu, affine)
        ct.header.set_xyzt_units('mm')
        result = totalsegmentator(ct, task='total', device='cpu', ml=True, roi_subset=names,
                                  nr_thr_resamp=1, nr_thr_saving=1)
        if result.shape != image.shape or not np.allclose(result.affine, affine, rtol=0, atol=1e-5):
            raise ValueError('椎骨预测未恢复至输入几何')
        values = np.asanyarray(result.dataobj)
        if not np.isin(values,[0,*selected]).all():
            raise ValueError('椎骨输出类别与预期不一致')
        spine = values != 0
    overlap = int(np.count_nonzero(spine & (heart != 0)))
    added = spine & (heart == 0)
    if not added.any():
        raise ValueError('没有独立椎骨区域，需复核来源')
    heart[added] = 11
    header = image.header.copy()
    header.set_data_dtype(np.uint8)
    output = nib.Nifti1Image(heart, image.affine, header)
    import gzip
    with args.output.open('xb') as stream, gzip.GzipFile(fileobj=stream, mode='wb', compresslevel=3) as compressed:
        output.to_file_map({'image':nib.FileHolder(fileobj=compressed)})
    np.testing.assert_array_equal(read_label(args.output, 11), heart)
    print(json.dumps(dict(geometry=args.geometry, working_affine=affine.tolist(),
                          heart_priority_overlap=overlap, vertebrae_voxels=int(added.sum()),
                          output_sha256=sha(args.output), reused_spine=bool(args.binary_spine))), flush=True)


if __name__ == '__main__':
    main()
