# 2026-11-29｜GPT-6｜代码助手2｜交界弱监督与逐通道偏移坐标。
# 2026-12-12｜先心代码助手2-2｜原图毫米监督映射至逐例有界网格。
import numpy as np
from scipy import ndimage
import torch
from torch.nn import functional as F

from .config import NAMES
from .grid import layout,sampling
from ...q_route1.events import CLASSES


PAIR_NAMES = ((('LV','RV'),('AO',)),(('PA',),('RV','AO')),
              (('PV',),('LA','RA','SVC','IVC')),(('SVC','IVC'),('LA','RA')),(('LV',),('RV',)),None)
PAIRS = tuple(tuple(tuple(CLASSES.index(name) for name in side) for side in pair)
              if pair is not None else None for pair in PAIR_NAMES)


def encode_point(point,pool_stride=2):
    point = np.asarray(point,dtype=np.float64)
    origin = sampling(pool_stride)['feature_origin']
    grid = np.floor((point-origin)/pool_stride+.5).astype(np.int64)
    return grid,(point-(origin+pool_stride*grid))/pool_stride


def decode_point(grid,offset,pool_stride=2):
    return sampling(pool_stride)['feature_origin']+pool_stride*np.asarray(grid)+pool_stride*np.asarray(offset)


def build_targets(support,valid,spacing,settings,independent=None,affine=None):
    if support.shape!=(11,*valid.shape) or support.dtype!=bool or valid.dtype!=bool or len(spacing)!=3 or (
            not np.isfinite(spacing).all() or min(spacing)<=0):
        raise ValueError('L1需要规范11通道允许类别、有效区和真实毫米间距')
    geometry = layout(valid.shape,settings)
    shape,stride = geometry['shape'],geometry['pool_stride']
    heat = np.zeros((6,*shape),np.float32)
    mask = np.zeros_like(heat,dtype=bool)
    offset = np.zeros((6,3,*shape),np.float32)
    offset_mask = np.zeros_like(heat,dtype=bool)
    exact = support.sum(0)==1
    points,states,collisions = [],[],[]
    for task,pair in enumerate(PAIRS):
        name = NAMES[task]
        reviewed = (independent or {}).get(name)
        if reviewed is not None:
            if reviewed.get('state') not in ('present','known_absent','unknown') or not reviewed.get('source'):
                raise ValueError('独立地标必须登记状态及来源')
            state = reviewed['state']
            centers = np.asarray(reviewed.get('points_mm',[]),dtype=np.float64).reshape(-1,3)
            if state=='present' and (not len(centers) or affine is None):
                raise ValueError('独立地标阳性需要毫米点及患者仿射')
            if not np.isfinite(centers).all() or (state!='present' and len(centers)):
                raise ValueError('独立地标状态与坐标不符')
            if state=='present':
                centers = np.linalg.solve(affine[:3,:3],(centers-affine[:3,3]).T).T
                if ((centers<0)|(centers>np.asarray(valid.shape)-1)).any():
                    raise ValueError('独立地标超出当前输入视野，须使用相符范围的参考')
            known = valid
            state = 'independent' if state=='present' else state
        elif pair is None or task not in settings['enabled_tasks']:
            centers,state,known = np.empty((0,3)),'unknown',np.zeros_like(valid)
        else:
            known = valid.copy()
            for c in set((*pair[0],*pair[1])):
                known &= exact | ~support[c]
            distances = []
            for classes in pair:
                foreground = support[list(classes)].any(0)&exact&valid
                distances.append(ndimage.distance_transform_edt(~foreground,sampling=spacing)
                                 if foreground.any() else np.full(valid.shape,np.inf))
            band = (distances[0]<=settings['radius_mm'])&(distances[1]<=settings['radius_mm'])&known
            components,count = ndimage.label(band)
            centers = np.asarray(ndimage.center_of_mass(band,components,range(1,count+1)),dtype=float).reshape(-1,3)
            state = 'weak_proxy' if count else 'unknown' if (valid&~known).any() else 'known_absent'
            del distances,components,band
        reliable = ndimage.distance_transform_edt(np.pad(known,1),sampling=spacing)[1:-1,1:-1,1:-1]>settings['radius_mm']
        if state!='unknown' and task in settings['enabled_tasks']:
            # 当前池化格覆盖的全部原体素均可靠，才提供阴性监督。
            padded = np.pad(reliable,tuple((0,stride*n-old) for n,old in zip(shape,valid.shape)))
            mask[task] = padded.reshape(shape[0],stride,shape[1],stride,shape[2],stride).all((1,3,5))
        collided = paint_points(heat,mask,offset,offset_mask,task,centers,spacing,settings,stride)
        points.append(centers.tolist())
        states.append(state)
        collisions.append(collided)
    return dict(heat=torch.from_numpy(heat)[None],mask=torch.from_numpy(mask)[None],
        offset=torch.from_numpy(offset)[None],offset_mask=torch.from_numpy(offset_mask)[None],
        points=points,states=states,collisions=collisions)


def paint_points(heat,mask,offset,offset_mask,task,centers,spacing,settings,pool_stride=2):
    shape = np.asarray(heat.shape[1:])
    collided = 0
    radius = np.ceil(3*settings['sigma_mm']/(pool_stride*np.asarray(spacing))).astype(int)
    for point in centers:
        g,d = encode_point(point,pool_stride)
        if (g<0).any() or (g>=shape).any():
            raise ValueError('L1编码点不在输出网格')
        index = tuple(g)
        lo,hi = np.maximum(0,g-radius),np.minimum(shape,g+radius+1)
        section = (task,*(slice(a,b) for a,b in zip(lo,hi)))
        if not mask[(task,*index)]:
            mask[section] = False
            continue
        axes = [np.arange(a,b) for a,b in zip(lo,hi)]
        distance = sum(((a.reshape(tuple(-1 if i==j else 1 for j in range(3)))-g[i])*pool_stride*spacing[i])**2
                       for i,a in enumerate(axes))
        np.maximum(heat[section],np.exp(-distance/(2*settings['sigma_mm']**2)),out=heat[section])
        if offset_mask[(task,*index)]:
            collided += 1
            if np.linalg.norm(d)>=np.linalg.norm(offset[(task,slice(None),*index)]):
                continue
        offset[(task,slice(None),*index)] = d
        offset_mask[(task,*index)] = True
    offset_mask[task] &= mask[task]
    return collided


def losses(logits,predicted_offset,target):
    if logits.shape!=target['heat'].shape or predicted_offset.shape!=target['offset'].shape:
        raise ValueError('L1输出与监督形状不符')
    result = {}
    for task in range(6):
        mask = target['mask'][:,task]
        if mask.any():
            z,y = logits[:,task][mask].float(),target['heat'][:,task][mask]
            p = z.sigmoid()
            positive = y==1
            raw = -(F.logsigmoid(z)*(1-p).square()*positive+
                    F.logsigmoid(-z)*p.square()*(1-y).pow(4)*(~positive))
            result[f'locator_{task}'] = (raw.sum()/positive.sum().clamp_min(1),1)
        selected = target['offset_mask'][:,task]
        if selected.any():
            raw = F.smooth_l1_loss(predicted_offset[:,task].movedim(1,-1)[selected],
                target['offset'][:,task].movedim(1,-1)[selected],beta=.1,reduction='sum')
            result[f'offset_{task}'] = (raw,int(selected.sum())*3)
    return result
