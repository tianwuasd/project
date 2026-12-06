from itertools import product
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ..q_route1.network import LocalNetwork
from .space import VESSELS, sample, to_mm
from .trace import trace_paths,supported_outlets
from .anatomy import AnatomyFields,FIELDS


def soft_occupancy(xyz,points,radii,scores,cutoff,tau):
    distances = torch.cdist(xyz,points)
    fractions = ((radii-distances)/tau).sigmoid()
    return (fractions*scores).masked_fill(distances>cutoff,0).amax(1)


def render_field(shape, affine, points, radii, scores, settings):
    result = affine.new_zeros(shape)
    if not points.numel():
        return result
    tile = settings['voxel_tile']
    cutoff = radii.detach()+settings['tail_tau']*settings['tau_mm']
    index = torch.linalg.solve(affine[:3,:3],(points-affine[:3,3]).T).T
    reach = cutoff[:,None]*torch.linalg.vector_norm(torch.linalg.inv(affine[:3,:3]),dim=1)
    for low in product(*(range(0,n,tile) for n in shape)):
        high = tuple(min(l+tile,n) for l,n in zip(low,shape))
        keep = ((index+reach>=index.new_tensor(low)) & (index-reach<=index.new_tensor(high)-1)).all(-1)
        if not keep.any():
            continue
        axes = [torch.arange(l,h,device=affine.device) for l,h in zip(low,high)]
        xyz = to_mm(torch.stack(torch.meshgrid(*axes,indexing='ij'),-1).reshape(-1,3).to(affine),affine)
        values = xyz.new_zeros(len(xyz))
        for selection in torch.where(keep)[0].split(settings['point_chunk']):
            args = (xyz,points[selection],radii[selection],scores[selection],cutoff[selection],settings['tau_mm'])
            local = checkpoint(soft_occupancy,*args,use_reentrant=False) if torch.is_grad_enabled() else soft_occupancy(*args)
            values = torch.maximum(values,local)
        region = tuple(slice(l,h) for l,h in zip(low,high))
        result[region] = values.reshape(tuple(h-l for l,h in zip(low,high)))
    return result


class DenseModel(nn.Module):
    def __init__(self, settings, labels):
        super().__init__()
        self.settings, self.labels = settings, labels
        self.backbone_precision = 'fp32'
        self.backbone = LocalNetwork(method='M01')
        del self.backbone.segmentation
        self.head = nn.Conv3d(24,31,1)
        self.edge = nn.Sequential(nn.Linear(3*25+8,64),nn.SiLU(),nn.Linear(64,1))
        self.receiver_names = tuple(labels[1:])+tuple(settings.get('extra_receivers',()))
        self.receiver_identity = nn.Linear(3*25+8,len(self.receiver_names))
        self.register_buffer('receiver_observations',torch.zeros(len(self.receiver_names),dtype=torch.long))
        self.visibility = nn.Conv3d(24,5,1)
        self.anatomy = AnatomyFields()
        self.geometry = nn.Conv3d(10,11,1,bias=False)
        nn.init.zeros_(self.geometry.weight)
        nn.init.zeros_(self.head.weight[20:])
        nn.init.zeros_(self.head.bias[20:])

    def forward(self, inputs, context, editable, matrix, roi_id,global_context,correction=None):
        with torch.autocast(inputs.device.type,dtype=torch.bfloat16,enabled=self.backbone_precision=='bf16'):
            feature,_,_ = self.backbone.dense_features(inputs,context)
        with torch.autocast(inputs.device.type,enabled=False):
            return self.forward_fields(feature.float(),inputs.float(),editable,matrix,roi_id,global_context.float(),correction)

    def forward_fields(self,feature,inputs,editable,matrix,roi_id,global_context,correction=None):
        fields = self.head(feature).float().split((5,5,5,5,11),1)
        center,raw_radius,ends,junction,boundary = fields
        radius = F.softplus(raw_radius)
        base = inputs[:,1:12].float()
        if self.settings['local_mode']=='boundary_unet':
            logits = base.clamp_min(self.settings['epsilon']).log()+boundary
            proposal = logits.softmax(1)
            exact = torch.where((boundary==0).all(1,keepdim=True),base+(proposal-proposal.detach()),proposal)
            return dict(probability=torch.where(editable,exact,base),support=editable,branches=[],edges=[],
                anatomy_fields=[],boundary_only=True,logits=logits)
        valid = inputs[:,15:16]>0
        affine = torch.as_tensor(matrix,device=inputs.device,dtype=torch.float32)
        features = torch.cat((feature.float(),inputs[:,:1]),1)
        branches,edges = [],[]
        visibility = self.visibility(feature).float()
        field_maps,field_records = self.anatomy(feature,global_context,editable,affine,roi_id,inputs[:,:1],self.settings['field_cut'])
        shape = tuple(inputs.shape[2:])
        base_np = base[0].detach().cpu().numpy()
        ct = inputs[0,0].detach().cpu().numpy()
        valid_np = valid[0,0].cpu().numpy()
        # 三组响应一次传到CPU，离散路径计算复用同一份响应。
        responses = torch.cat((center[0],ends[0],junction[0]),0).detach().sigmoid().cpu().numpy()
        blood = ct[valid_np & (base_np[[self.labels.index(c) for c in (*VESSELS,'LA','RA','LV','RV')]].max(0)>.5)]
        contrast = np.zeros_like(valid_np)
        if blood.size:
            low,high = np.quantile(blood,[.05,.95])
            contrast = valid_np & (ct>=low)&(ct<=high)
        for k,name in enumerate(VESSELS):
            strength = center[0,k].sigmoid()
            strength_np = responses[k]
            candidate = (strength_np>=self.settings['center_cut']) & valid_np & (
                (base_np[self.labels.index(name)]>=self.settings['base_cut']) |
                ((strength_np>=self.settings['image_center_cut']) & contrast))
            objects_np = {t:base_np[self.labels.index(t)] for t in self.labels[1:] if t not in (name,'Myo')}
            likelihood = np.maximum(strength_np,np.maximum.reduce(list(objects_np.values())))
            objects_np['unknown'] = (contrast & (base_np[1:].max(0)<self.settings['object_cut']) &
                (strength_np<self.settings['center_cut'])).astype('float32')
            indices = trace_paths(candidate,strength_np,responses[5+k],responses[10+k],
                matrix,self.settings)
            for number,index in enumerate(indices):
                loc = torch.as_tensor(index.T,device=inputs.device).unbind()
                points = to_mm(torch.as_tensor(index,device=inputs.device,dtype=torch.float32),affine)
                r,s = radius[0,k][loc],strength[loc]
                branch_id = f'{roi_id}/{name}/{number}'
                if correction is not None and branch_id in correction.get('branch_ids',[]):
                    r = self.replace_radius(points,r,correction)
                visible_score = visibility[0,k][loc].sigmoid()
                trained_visibility = bool(self.anatomy.trained[len(FIELDS)+k])
                branches.append(dict(id=branch_id,structure=name,roi=roi_id,points_mm=points,
                    radius_mm=r,ct=inputs[0,0][loc],visible=(visible_score.detach()>=self.settings['field_cut']).cpu().tolist()
                    if trained_visibility else [None]*len(index),visibility_score=visible_score,
                    center_score=s,endpoint_score=ends[0,k][loc].sigmoid()[[0,-1]],
                    junction_score=junction[0,k][loc].sigmoid()[[0,-1]]))
                for side in (0,1):
                    path = points if side else points.flip(0)
                    rad = r if side else r.flip(0)
                    length = torch.linalg.vector_norm(path[1:]-path[:-1],dim=1)
                    remaining = F.pad(length.flip(0).cumsum(0).flip(0),(0,1))
                    tail = remaining<=self.settings['corridor_mm']
                    if int(tail.sum())<2:
                        continue
                    outlets = supported_outlets(index[-1] if side else index[0],contrast,likelihood,
                        objects_np,matrix,self.settings)
                    for (proposal,component),(extension,contact) in outlets.items():
                        ext = torch.as_tensor(extension[1:],device=inputs.device)
                        corridor = torch.cat((path[tail],to_mm(ext.to(affine),affine)))
                        corridor_radius = torch.cat((rad[tail],radius[0,k][ext.T.unbind()]))
                        at,visible = sample(features,corridor,affine,valid)
                        if not visible.all():
                            continue
                        klass = self.labels.index(proposal) if proposal!='unknown' else 0
                        confidence = base[0,klass][tuple(extension[-1])]
                        tangent = F.normalize(corridor[-1]-corridor[-2],dim=0)
                        # 每个受纳端使用其沿途概率加权的影像表示。
                        object_path,_ = sample(base[:,klass:klass+1],corridor,affine,valid)
                        object_feat = (at*object_path).sum(0)/object_path.sum().clamp_min(1e-8)
                        along_visibility,_ = sample(visibility[:,k:k+1],corridor,affine,valid)
                        visible_score_path = along_visibility.sigmoid().amin()
                        vector = torch.cat((at[0],object_feat,at.mean(0),corridor[-1]-corridor[0],
                            tangent,confidence.reshape(1),visible_score_path.reshape(1)))
                        logit = self.edge(vector).reshape(())
                        identity = self.receiver_identity(vector)
                        scores = identity.detach().softmax(0)
                        winner = int(scores.argmax())
                        identified = bool(self.receiver_observations[winner] and scores[winner]>=self.settings['field_cut'])
                        target = self.receiver_names[winner] if identified else 'unknown'
                        eid = f'{branch_id}/{side}/{proposal}/{component}'
                        if correction is not None and eid in correction.get('edge_ids',[]):
                            logit = logit.new_tensor(correction['edge_changes'][eid]).logit(eps=self.settings['epsilon'])
                        edges.append(dict(id=eid,source=branch_id,target=target,structure=name,
                            opening_id=eid,receiver_id=eid+'/receiver',candidate_label=proposal,
                            contact_mm=to_mm(torch.as_tensor(contact,device=affine.device,dtype=affine.dtype),affine),
                            receiver_names=self.receiver_names,identity_logit=identity,identity_verified=identified,
                            relation='candidate_connection',opening_mm=corridor[-1],path_mm=corridor,
                            path_radius_mm=corridor_radius,path_ct=at[:,-1],logit=logit,roi=roi_id,
                            path_visible=(along_visibility[:,0].detach().sigmoid()>=self.settings['field_cut']).cpu().tolist()
                            if trained_visibility else [None]*len(corridor),
                            visibility_score=visible_score_path,visible=bool(visible_score_path>=self.settings['field_cut'])
                            if trained_visibility else None))
        maps = self.render_concepts(shape,affine,branches,edges)
        assessed = self.anatomy.trained[len(FIELDS):len(FIELDS)+len(VESSELS)].bool().view(1,-1,1,1,1)
        visible_volume = (~assessed) | (visibility.detach().sigmoid()>=self.settings['field_cut'])
        maps = maps*visible_volume.repeat(1,2,1,1,1)
        support = editable & (maps.amax(1,keepdim=True)>0)
        residual = boundary
        if self.settings['geometry_writeback']:
            residual = residual+self.geometry(maps).float()
        logits = base.clamp_min(self.settings['epsilon']).log()+residual
        proposal = logits.softmax(1)
        exact = torch.where((residual==0).all(1,keepdim=True),base+(proposal-proposal.detach()),proposal)
        return dict(probability=torch.where(support,exact,base),support=support,branches=branches,
            logits=torch.where(support,logits,base.clamp_min(self.settings['epsilon']).log()),
            field_maps=field_maps,match_mm=self.settings['match_mm'],anatomy_fields=field_records,
            visibility=visibility,edges=edges,center=center,radius=radius,end=ends,
            junction=junction,tubes=maps[:,:5])

    def replace_radius(self,points,radii,correction):
        target = points.new_tensor(correction['point_mm'])
        distance = torch.linalg.vector_norm(points-target,dim=-1)
        i = distance.argmin()
        if distance[i]>self.settings['match_mm'] or not np.isfinite(correction['radius_mm']) or correction['radius_mm']<=0:
            raise ValueError('干预半径或点位缺少合格参考')
        result = radii.clone()
        result[i] = correction['radius_mm']
        return result

    def render_concepts(self,shape,affine,branches,edges):
        maps = []
        for kind,records in [('branch',branches),('edge',edges)]:
            for name in VESSELS:
                selected = [r for r in records if r['structure']==name]
                if not selected:
                    maps.append(affine.new_zeros(shape))
                    continue
                if kind=='branch':
                    points = torch.cat([r['points_mm'] for r in selected])
                    radius = torch.cat([r['radius_mm'] for r in selected])
                    scores = torch.cat([r['center_score'] for r in selected])
                else:
                    points = torch.cat([r['path_mm'] for r in selected])
                    radius = torch.cat([r['path_radius_mm'] for r in selected])
                    scores = torch.cat([r['logit'].sigmoid().expand(len(r['path_mm'])) for r in selected])
                visible = 'visible' if kind=='branch' else 'path_visible'
                keep = torch.tensor([v is not False for r in selected for v in r[visible]],device=points.device,dtype=torch.bool)
                maps.append(render_field(shape,affine,points[keep],radius[keep],scores[keep],self.settings))
        return torch.stack(maps)[None]
