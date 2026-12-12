# 2026-11-29｜GPT-6｜代码助手2｜扩大视野的像素中心、监督与融合逆映射。
# 2026-12-12｜先心代码助手2-2｜局部上下文使用逐例真实特征坐标。
import numpy as np
import torch
from torch.nn import functional as F

from ...q_route1.geometry import crop_local_input,sample_context
from .space import local_affine


def transform(source_size,network_size=128):
    scale = source_size/network_size
    value = np.eye(4)
    value[:3,:3] *= scale
    value[:3,3] = (scale-1)/2
    return value


def local_inputs(entry,probability,features,candidate,row,network_size=128,*,feature_origin=.5,feature_stride=16):
    source_size = candidate.crop_size
    if source_size not in (128,160) or network_size!=128:
        raise ValueError('L1读取视野需为128或160，局部网络固定128')
    start = candidate.start
    image = entry['image']
    inputs,editable = crop_local_input(image,probability,start,source_size)
    if source_size!=network_size:
        ct = F.interpolate(inputs[:,:1],size=(network_size,)*3,mode='trilinear',align_corners=False)
        p = F.interpolate(inputs[:,1:12],size=(network_size,)*3,mode='trilinear',align_corners=False)
        valid = F.interpolate(inputs[:,15:16],size=(network_size,)*3,mode='nearest-exact')>0
        axes = [s+(torch.arange(network_size,dtype=torch.float32)+.5)*source_size/network_size-.5 for s in start]
        coordinates = torch.stack(torch.meshgrid(*(2*(a+.5)/n-1 for a,n in zip(axes,entry['image'].shape[1:])),indexing='ij'))[None]
        p *= valid
        p[:,0] += ~valid[:,0]
        inputs = torch.cat((ct,p,coordinates,valid.float()),1)
        editable = valid.clone()
        margin = network_size//8
        editable[:,:,:margin] = False
        editable[:,:,-margin:] = False
        editable[:,:,:,:margin] = False
        editable[:,:,:,-margin:] = False
        editable[:,:,:,:,:margin] = False
        editable[:,:,:,:,-margin:] = False
    affine = local_affine(entry,start,row)@transform(source_size,network_size)
    scale = source_size/network_size
    center = tuple(s+(source_size-1)/2 for s in start)
    context = sample_context(features,center,feature_origin=feature_origin,feature_stride=feature_stride,samples=network_size//8,
                             sample_step=16*scale)
    return inputs,editable,start,affine,context


def local_labels(entry,candidate,size=128):
    axes = [np.clip(np.arange(s,s+candidate.crop_size),0,n-1) for s,n in zip(candidate.start,entry['label'].shape)]
    raw = entry['label'][np.ix_(*axes)]
    if candidate.crop_size!=size:
        raw = F.interpolate(torch.as_tensor(raw.copy(),dtype=torch.float32)[None,None],size=(size,)*3,
                            mode='nearest-exact')[0,0].numpy().astype(entry['label'].dtype)
    return raw


def fusion_region(delta,weight,start,candidate,size=128):
    if size!=128 or candidate.crop_size not in (128,160) or tuple(delta.shape[-3:])!=(96,)*3 or tuple(weight.shape)!=(96,)*3:
        raise ValueError('L1融合需要96³网络核心及相符权重')
    core_size = candidate.crop_size*3//4
    if core_size!=delta.shape[-1]:
        numerator = F.interpolate(delta*weight,size=(core_size,)*3,mode='trilinear',align_corners=False)
        weight = F.interpolate(weight[None,None].float(),size=(core_size,)*3,
                               mode='trilinear',align_corners=False)[0,0]
        delta = numerator/torch.where(weight>0,weight,torch.ones_like(weight))
    source_start = tuple(s+candidate.crop_size//8 for s in start)
    return delta,source_start,weight
