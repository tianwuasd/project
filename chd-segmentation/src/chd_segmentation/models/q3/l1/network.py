# 2026-11-29｜GPT-6｜代码助手2｜六通道地标与逐通道偏移网络。
# 2026-12-12｜先心代码助手2-2｜有界输入与逐例池化坐标。
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ...q_route1.network import Residual,Decoder
from .grid import layout,sampling


class LocalizerL1(nn.Module):
    def __init__(self,settings=None):
        super().__init__()
        self.settings = dict(settings or {})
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

    def forward_pooled(self,image,valid,pool_stride=None):
        if image.shape!=valid.shape or image.ndim!=5 or image.shape[1]!=1 or any(n%8 for n in image.shape[2:]):
            raise ValueError('L1池化影像与视野须同形状，边长为8的倍数')
        limit = self.settings.get('max_input_size')
        if pool_stride is None:
            if limit is not None:
                raise ValueError('有界L1池化输入需要显式记录当前病例的池化步长')
            pool_stride = 2
        geometry = sampling(pool_stride)
        if limit is not None and max(image.shape[2:])>limit:
            raise ValueError('L1池化输入超过当前配方的最大边长')
        l0 = self._call(self.l0,torch.cat((image,valid),1))
        l1 = self._call(self.l1,l0)
        l2 = self._call(self.l2,l1)
        l3 = self._call(self.l3,l2)
        context = self._call(self.context,l3)
        decoded = self._call(self.d0,self._call(self.d1,self._call(self.d2,context,l2),l1),l0)
        logits = self.heatmap_head(decoded)
        offset = self.offset_head(decoded).view(image.shape[0],6,3,*image.shape[2:]).tanh()
        # 平均池化首格中心由步长确定；对称卷积不移动格点中心。
        return dict(logits=logits,heatmap=logits.sigmoid(),offset=offset,
            features=context,valid=valid,**geometry)

    def forward(self,image,valid):
        geometry = layout(image.shape[2:],self.settings)
        stride = geometry['pool_stride']
        padding = [v for n,out in reversed(list(zip(image.shape[2:],geometry['shape']))) for v in (0,out*stride-n)]
        return self.forward_pooled(F.avg_pool3d(F.pad(image,padding,mode='replicate'),stride,stride),
                                  F.avg_pool3d(F.pad(valid.float(),padding),stride,stride),stride)
