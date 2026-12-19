import hashlib
import math
import os
import time
from contextlib import closing
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def prompts(dictionary, concepts):
    import openpyxl

    book = openpyxl.load_workbook(dictionary, read_only=True, data_only=True)
    terms = {row[0]: row[2] for row in book['Imaging concepts'].values if row and row[0] in concepts}
    math_rows = {row[0]: row[1] for row in book['Mathematical concepts'].values if row and row[0] in concepts}
    math_terms = [math_rows[k] for k in concepts[134:]]
    book.close()
    if len(terms) != 134 or len(math_terms) != 37 or concepts[134:] != [f'M{i:02}' for i in range(1, 38)]:
        raise ValueError('概念字典与矩阵不一致')
    names = dict(LV='left ventricle', RV='right ventricle', AO='aorta',
                 PA='pulmonary artery', LA='left atrium', RA='right atrium',
                 PV='pulmonary vein', SVC='superior vena cava', IVC='inferior vena cava')
    anatomy = {
        9: 'Separate proximal great artery components',
        10: 'Relatively large proximal aortic volume compared with the pulmonary artery',
        11: 'Relatively wide distal aorta compared with the pulmonary trunk',
        12: 'Abnormal aortic position relative to the spine at the arch',
        13: 'Abnormal aortic position relative to the spine inferiorly',
        14: 'Abnormal aortic position relative to the spine at mid level',
        15: 'Pulmonary venous drainage into the left atrium',
        19: 'Discontinuity between the proximal and distal aorta',
        20: 'Focal narrowing of the aortic arch',
        21: 'Focal narrowing of the descending aorta',
        22: 'Multiple separate superior vena cava components',
        28: 'Pulmonary trunk narrowing', 29: 'Narrowing near the pulmonary valve',
        30: 'Narrowing above the pulmonary valve', 31: 'Narrowing below the pulmonary valve',
        32: 'A loop formed by the great arteries', 33: 'Focal great artery narrowing',
        34: 'Atypical great artery branching pattern', 35: 'Disconnected left atrial components',
    }
    for i, label in enumerate(math_terms, 1):
        if i in anatomy:
            phrase = anatomy[i]
        else:
            src, _, dst, kind = label.split()
            prefix = 'A direct connection' if kind == 'path' else 'Multiple connections'
            phrase = f'{prefix} between the {names[src]} and the {names[dst]}'
        terms[f'M{i:02}'] = phrase
    return [(f'{terms[key]} is present.', f'{terms[key]} is absent.') for key in concepts]


def prepare(path, spacing, offset, author_shape=None):
    import nibabel as nib

    image = nib.load(path)
    if author_shape is not None:
        # CHD1282 的单位矩阵仅标记数组方向，物理间距取自已核摘要的作者清单。
        if (image.shape != author_shape or image.get_data_dtype().name != 'float64'
                or not np.array_equal(image.affine, np.eye(4))
                or image.header.get_zooms() != (1, 1, 1)
                or image.header.get_xyzt_units() != ('unknown', 'unknown')
                or int(image.header['qform_code']) != 0 or int(image.header['sform_code']) != 2
                or image.dataobj.slope != 1 or image.dataobj.inter != 0 or offset != 1024):
            raise ValueError('CHD1282 原始影像头与已核来源不一致')
    elif len(image.shape) != 3 or not np.allclose(image.header.get_zooms(), spacing, rtol=1e-4):
        raise ValueError('需要预先核定方向及间距的三维 NIfTI')
    a = image.get_fdata(dtype=np.float32, caching='unchanged')
    if not np.isfinite(a).all():
        raise ValueError('影像存在非有限值')
    x = torch.from_numpy(a.transpose(2, 0, 1).copy()).sub_(offset).clamp_(-1000, 1000)
    sx, sy, sz = spacing
    shape = [int(n * scale) for n, scale in zip(x.shape, (sz/1.5, sx/0.75, sy/0.75))]
    x = F.interpolate(x[None, None], shape, mode='trilinear', align_corners=False)[0, 0] / 1000
    target = (240, 480, 480)
    starts = [max((n - t) // 2, 0) for n, t in zip(shape, target)]
    x = x[tuple(slice(start, start+t) for start, t in zip(starts, target))]
    pads = [t - n for t, n in zip(target, x.shape)]
    return F.pad(x, [v for p in reversed(pads) for v in (p//2, p-p//2)], value=-1)[None, None]


def backbone(weights, bert, device):
    if bert.parent.name == 'snapshots' and bert.parent.parent.name == 'models--microsoft--BiomedVLP-CXR-BERT-specialized':
        os.environ['HF_HUB_CACHE'] = str(bert.resolve().parents[2])
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    from transformer_maskgit import CTViT
    from transformers import BertModel, BertTokenizer
    from ct_clip import CTCLIP

    tok = BertTokenizer.from_pretrained(str(bert), do_lower_case=True, local_files_only=True)
    text = BertModel.from_pretrained(str(bert), local_files_only=True)
    text.resize_token_embeddings(len(tok))
    image = CTViT(dim=512, codebook_size=8192, image_size=480, patch_size=20,
                  temporal_patch_size=10, spatial_depth=4, temporal_depth=4, dim_head=32, heads=8)
    net = CTCLIP(image_encoder=image, text_encoder=text, dim_image=294912, dim_text=768,
                 dim_latent=512, extra_latent_projection=False, use_mlm=False,
                 downsample_image_embeds=False, use_all_token_embeds=False)
    state = torch.load(weights, weights_only=True, map_location='cpu', mmap=True)
    # 旧版 BERT 会把固定位置编号写入权重。仅允许与当前模型完全相同的编号。
    key = 'text_transformer.embeddings.position_ids'
    if key in state and key not in net.state_dict():
        positions = net.text_transformer.embeddings.position_ids
        if state[key].dtype != positions.dtype or not torch.equal(state[key], positions):
            raise ValueError('BERT 固定位置编号与模型不符')
        net.text_transformer.embeddings.register_buffer('position_ids', positions, persistent=True)
    net.load_state_dict(state, strict=True)
    return net.eval().requires_grad_(False).to(device), tok


@torch.inference_mode()
def load_image(row):
    index, path, spacing, offset, sha, *shape = row
    if digest(path) != sha:
        raise ValueError(f'输入摘要变化，行号 {index}')
    return index, prepare(path, spacing, offset, *shape)


def images(rows, workers, args):
    wait = None if args.experiment == 'E1' and not args.verify_pair else args.wait
    if workers:
        from acceleration import prefetch
        yield from prefetch(rows, load_image, workers, wait)
        return
    for row in rows:
        if args.auto:
            from acceleration import wait_memory
            wait_memory(wait)
        yield load_image(row)


@torch.inference_mode()
def encode_worker(rank, devices, threads, rows, pairs, args, identity, workers=0):
    start_time = time.monotonic()
    torch.set_num_threads(threads)
    device = devices[rank]
    net, tokenizer = backbone(args.weights, args.bert, device)
    loaded = time.monotonic()
    if rank == 0 and not args.resume_cache:
        phrases = [s for pair in pairs for s in pair]
        chunks = []
        for start in range(0, len(phrases), 32):
            tok = tokenizer(phrases[start:start+32], padding=True, return_tensors='pt').to(device)
            hidden = net.text_transformer(tok.input_ids, attention_mask=tok.attention_mask)[0]
            chunks.append(F.normalize(net.to_text_latent(hidden[:, 0]), dim=-1).cpu())
        text = torch.cat(chunks).reshape(171, 2, -1)
        temperature = math.exp(-net.temperature.item())
        if not torch.isfinite(text).all() or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError('文本编码或温度异常')
        if not args.verify_pair:
            with (args.cache / 'text.pt').open('xb') as file:
                torch.save(dict(text=text, identity=identity, temperature=temperature), file)
    with closing(images(rows[rank::len(devices)], workers, args)) as batches:
        ready = time.monotonic()
        for index, image in batches:
            prepared = time.monotonic()
            x = image.to(device)
            del image
            tokens = net.visual_transformer(x, return_encoded_tokens=True)
            z = net.to_visual_latent(tokens.mean(1).flatten(1))
            vector = F.normalize(z, dim=-1)[0].cpu()
            if vector.shape != (512,) or not torch.isfinite(vector).all() or vector.norm() < .99:
                raise ValueError('影像编码异常')
            if not args.verify_pair:
                with (args.cache / f'{index}.pt').open('xb') as file:
                    torch.save(vector, file)
            else:
                print(f'verified={index} dimensions={vector.numel()} norm={vector.norm().item()} '
                      f'input_wait_s={prepared-ready:.3f} gpu_s={time.monotonic()-prepared:.3f} '
                      f'identity={identity}', flush=True)
            del x, tokens, z
            print(f'worker={rank} completed={index}', flush=True)
            ready = time.monotonic()
    if args.verify_pair:
        print(f'load_s={loaded-start_time:.3f} total_s={time.monotonic()-start_time:.3f} '
              f'gpu_peak_allocated_bytes={torch.cuda.max_memory_allocated(device)}', flush=True)
