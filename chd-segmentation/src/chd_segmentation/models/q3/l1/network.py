# 2026-11-29｜GPT-6｜代码助手2｜六通道地标与逐通道偏移网络。
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ...q_route1.network import Residual,Decoder


class LocalizerL1(nn.Module):
    def __init__(self):
        super().__init__()
        self.l0 = nn.Sequential(nn.Conv3d(2,16,3,padding=1,bias=False),nn.GroupNorm(8,16),nn.SiLU(),Residual(16,16))
        self.l1,self.l2,self.l3 = Residual(16,32,2),Residual(32,64,2),Residual(64,96,2)
        self.d2,self.d1,self.d0 = Decoder(64,64),Decoder(64,32),Decoder(32,16)
        self.context = nn.Conv3d(96,64,1)
        self.heatmap_head = nn.Conv3d(16,6,1)
        self.offset_head = nn.Conv3d(16,18,1)
        nn.init.constant_(self.heatmap_head.bias,-2.19)

    def _call(self,module,*args):
        if self.training and torch.is_grad_enabled():
            return checkpoint(module,*args,use_reentrant=False)
        return module(*args)

    def forward_pooled(self,image,valid):
        if image.shape!=valid.shape or image.ndim!=5 or image.shape[1]!=1 or any(n%8 for n in image.shape[2:]):
            raise ValueError('L1池化影像与视野须同形状，边长为8的倍数')
        l0 = self._call(self.l0,torch.cat((image,valid),1))
        l1 = self._call(self.l1,l0)
        l2 = self._call(self.l2,l1)
        l3 = self._call(self.l3,l2)
        context = self._call(self.context,l3)
        decoded = self._call(self.d0,self._call(self.d1,self._call(self.d2,context,l2),l1),l0)
        logits = self.heatmap_head(decoded)
        offset = self.offset_head(decoded).view(image.shape[0],6,3,*image.shape[2:]).tanh()
        # 平均池化2的首格中心0.5；奇数卷积对称padding不移动格点中心。
        return dict(logits=logits,heatmap=logits.sigmoid(),offset=offset,
            features=context,valid=valid,feature_origin=.5,feature_stride=16,pool_stride=2)

    def forward(self,image,valid):
        padding = [v for n in reversed(image.shape[2:]) for v in (0,(-n)%16)]
        return self.forward_pooled(F.avg_pool3d(F.pad(image,padding,mode='replicate'),2,2),
                                  F.avg_pool3d(F.pad(valid.float(),padding),2,2))
