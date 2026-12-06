import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize
import torch
from torch.nn import functional as F

from .evidence import matched_edges
from .space import VESSELS,sample
from .anatomy import anatomy_losses


def prepare_field_supervision(support, editable, affine, labels, settings, unannotated=()):
    # 2026-12-06｜GPT-6｜N3：纯标签几何只计算一次，分母不依赖网络响应。
    if set(unannotated)-set(labels[1:]):
        raise ValueError('缺标辅助监督类别与局部输出不符')
    allowed = np.asarray(support,dtype=bool)
    valid = editable[0,0].detach().cpu().numpy().copy()
    if (valid & ~allowed.any(0)).any():
        raise ValueError('有效体素缺少许可类别')
    active = valid & ~allowed.all(0)
    exact = allowed.sum(0)==1
    counts = {'seg':int(active.sum())} if active.any() else {}
    reviewed = {name:valid & (exact | ~allowed[i]) for i,name in enumerate(labels[1:],1)
                if name not in unannotated} if active.any() else {}
    counts.update({'dice_'+name:1 for name,mask in reviewed.items() if mask.any()})
    result = dict(allowed=allowed,valid=valid,active=active,exact=exact,reviewed=reviewed,vessels=[],counts=counts)
    if settings['local_mode']=='boundary_unet':
        return result
    metric = affine[:3,:3].T @ affine[:3,:3]
    if not np.allclose(metric,np.diag(np.diag(metric)),atol=1e-4):
        raise ValueError('骨架内切半径需要正交的物理采样轴')
    spacing = np.sqrt(np.diag(metric))
    interior = ndimage.binary_erosion(valid,structure=np.ones((3,3,3),bool))
    result['interior'] = interior
    for k,name in enumerate(VESSELS):
        if name in unannotated:
            continue
        channel = labels.index(name)
        mask = exact & allowed[channel]
        usable = interior & (exact | ~allowed[channel])
        if not usable.any():
            continue
        skeleton = skeletonize(mask)
        degree = ndimage.convolve(skeleton.astype('uint8'),np.ones((3,3,3),'uint8'),mode='constant')-skeleton
        radius = ndimage.distance_transform_edt(mask,sampling=spacing)
        distance_known = ndimage.distance_transform_edt(np.pad(usable,1),sampling=spacing)[1:-1,1:-1,1:-1]
        reliable = {key:usable if key=='center' else usable & (distance_known>radius+settings['path_search_mm'])
                    for key in ('center','end','junction')}
        targets = dict(center=skeleton,end=skeleton&(degree==1),junction=skeleton&(degree>=3))
        centers = skeleton & usable & (radius<distance_known)
        for key,selector in reliable.items():
            if selector.any():
                counts[key] = counts.get(key,0)+int(selector.sum())
        if centers.any():
            counts['radius'] = counts.get('radius',0)+int(centers.sum())
        counts['tube'] = counts.get('tube',0)+int(usable.sum())
        result['vessels'].append(dict(index=k,mask=mask,usable=usable,skeleton=skeleton,degree=degree,
            radius=radius,distance_known=distance_known,reliable=reliable,targets=targets,centers=centers))
    return result


def field_losses(out, support, editable, affine, labels, reference, settings,*,unannotated=(),prepared=None):
    geometry = prepare_field_supervision(support,editable,affine,labels,settings,unannotated) if prepared is None else prepared
    allowed = torch.as_tensor(geometry['allowed'],device=editable.device)
    valid = torch.as_tensor(geometry['valid'],device=editable.device)
    active = torch.as_tensor(geometry['active'],device=editable.device)
    losses = {}
    if active.any():
        lp = out['logits'][0,:,active].float()
        ce = lp.logsumexp(0)-lp.masked_fill(~allowed[:,active],-torch.inf).logsumexp(0)
        losses['seg'] = (ce.sum(),ce.numel())
        probability = out['probability'][0].float()
        for channel,name in enumerate(labels[1:],1):
            if name not in geometry['reviewed']:
                continue
            reviewed = torch.as_tensor(geometry['reviewed'][name],device=editable.device)
            if reviewed.any():
                pred = probability[channel][reviewed]
                truth = allowed[channel][reviewed].float()
                denominator = pred.sum()+truth.sum()
                loss = 1-(2*(pred*truth).sum()+settings['epsilon'])/(denominator+settings['epsilon'])
                losses['dice_'+name] = loss,1
    if out.get('boundary_only'):
        return losses
    def accumulate(key, value, count):
        if key in losses:
            old,n = losses[key]
            losses[key] = old+value,n+count
        else:
            losses[key] = value,count
    for item in geometry['vessels']:
        k,mask,usable = item['index'],item['mask'],item['usable']
        v = torch.from_numpy(usable).to(valid.device)
        radius = item['radius']
        for key,target in item['targets'].items():
            reliable = item['reliable'][key]
            if reliable.any():
                target = torch.as_tensor(target[reliable],device=valid.device,dtype=torch.float32)
                selector = torch.as_tensor(reliable,device=valid.device)
                accumulate(key,F.binary_cross_entropy_with_logits(out[key][0,k][selector],target,reduction='sum'),len(target))
        # 边界及未知区域以外的真实轮廓才支持内切半径。
        centers = item['centers']
        if centers.any():
            target = torch.as_tensor(radius[centers],device=valid.device,dtype=torch.float32)
            accumulate('radius',F.smooth_l1_loss(out['radius'][0,k][torch.from_numpy(centers).to(valid.device)],
                target,reduction='sum'),len(target))
        tube = out['tubes'][0,k][v]
        truth = torch.as_tensor(mask[usable],device=valid.device,dtype=tube.dtype)
        accumulate('tube',F.binary_cross_entropy(tube.clamp(settings['epsilon'],1-settings['epsilon']),
            truth,reduction='sum'),len(truth))
    for k,name in enumerate(VESSELS):
        items = [r for r in reference.get('visibility',[]) if r['structure']==name]
        if not items:
            continue
        if any(not r.get('reference_source') or type(r['visible'])!=bool for r in items):
            raise ValueError('可见性监督需要逐点独立参考')
        coords = torch.tensor([r['point_mm'] for r in items],dtype=torch.float32,device=valid.device)
        logits,good = sample(out['visibility'][:,k:k+1],coords,torch.as_tensor(affine,device=valid.device,
            dtype=torch.float32),editable)
        truth = coords.new_tensor([r['visible'] for r in items])
        if good.any():
            accumulate('visibility_'+name,F.binary_cross_entropy_with_logits(logits[:,0][good],truth[good],reduction='sum'),
                       int(good.sum()))
    matrix = torch.as_tensor(affine,device=valid.device,dtype=torch.float32)
    for b in reference.get('branches',[]):
        if not all(b.get(k) for k in ('reference_source','radius_mm','points_mm','visible','structure')):
            continue
        coords = matrix.new_tensor(b['points_mm'])
        truth = matrix.new_tensor(np.asarray(b['radius_mm'],dtype=float))
        visible = torch.tensor([v is True for v in b['visible']],device=valid.device,dtype=torch.bool)
        if coords.shape!=(len(truth),3) or visible.shape!=truth.shape:
            raise ValueError('独立截面半径与中心线采样不匹配')
        k = VESSELS.index(b['structure'])
        r,good = sample(out['radius'][:,k:k+1],coords,matrix,editable)
        good &= visible & torch.isfinite(truth) & (truth>0)
        if good.any():
            accumulate('independent_radius',F.smooth_l1_loss(r[good,0],truth[good],reduction='sum'),int(good.sum()))
    anatomy_losses(out,reference,accumulate)
    from .references import reviewed_edge
    refs = [r for r in reference.get('edges',[]) if reviewed_edge(r)]
    for i,j in matched_edges(out['edges'],refs,settings['match_mm']):
        ref = refs[j]
        if not ref.get('reference_source') or type(ref['connected']) is not bool:
            raise ValueError('逐边监督缺少独立参考')
        z = out['edges'][i]['logit']
        edge = out['edges'][i]
        if ref['connected'] and ref['target'] in edge['receiver_names']:
            identity = edge['identity_logit']
            index = edge['receiver_names'].index(ref['target'])
            accumulate('receiver_'+ref['target'],F.cross_entropy(identity[None],identity.new_tensor([index],dtype=torch.long)),1)
        accumulate('edge',F.binary_cross_entropy_with_logits(z,z.new_tensor(float(ref['connected']))),1)
    return losses


def patient_loss(batch, weights, gather):
    local = [(patient,{k:n for k,(_,n) in fields.items()}) for patient,fields in batch]
    totals = {}
    for rows in gather(local):
        for patient,fields in rows:
            for key,n in fields.items():
                counts = totals.setdefault(key,{})
                counts[patient] = counts.get(patient,0)+n
    result = None
    for patient,fields in batch:
        for key,(value,_) in fields.items():
            term = value*(weights[key]/(len(totals[key])*totals[key][patient]))
            result = term if result is None else result+term
    return (result,{key:len(totals.get(key,{})) for key in weights},
            {key:sum(totals.get(key,{}).values()) for key in weights})


def segmentation_gradients(model,batch):
    values = [fields['seg'][0]/fields['seg'][1] for _,fields in batch if 'seg' in fields]
    if not values or not any(v.requires_grad for v in values):
        return dict(reason='no_differentiable_segmentation_reference')
    parameters = [model.geometry.weight,model.head.weight,model.edge[-1].weight]
    a,h,e = torch.autograd.grad(sum(values),parameters,retain_graph=True,allow_unused=True)
    def norm(t):
        return None if t is None else float(t.detach().norm())
    return dict(adapter=norm(a),center=norm(h[:5]) if h is not None else None,
        radius=norm(h[5:10]) if h is not None else None,edge=norm(e))
