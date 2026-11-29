from contextlib import nullcontext
import math
import numpy as np
import torch
from ..q_route1.fusion import ProbabilityFusion
from ..stunet.streaming import tiles


class DeltaFusion(ProbabilityFusion):
    def __init__(self,base,order,workspace):
        self.base,self.order,self.workspace = base,order,workspace
        if workspace is None:
            self.total = torch.zeros_like(base)
            self.weights = torch.zeros_like(base[:,:1])
        else:
            shape = tuple(base.shape[-3:])
            workspace.check_disk(math.prod(shape)*48)
            self.total = torch.from_numpy(workspace.create('q3_delta',(11,*shape),np.float32))[None]
            self.weights = torch.from_numpy(workspace.create('q3_weights',shape,np.float32))[None,None]

    def finish(self):
        budget = self.workspace.block_bytes if self.workspace else 16*2**20
        for section in tiles(tuple(self.base.shape[-3:]),max(1,budget//160)):
            with self.workspace.boundary() if self.workspace else nullcontext():
                index = (slice(None),slice(None),*section)
                base = self.base[index][:,self.order]
                self.total[index].div_(self.weights[index].clamp_min(1)).add_(base)
                if not self.total[index].isfinite().all():
                    raise ValueError('方案A融合概率非有限')
            if self.workspace:
                self.workspace.release()
        return self.total
