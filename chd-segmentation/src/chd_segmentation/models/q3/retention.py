# 2026-12-06｜GPT-6｜N3：驻留载荷使用独立额度，退出时释放引用与票据。
import sys
import numpy as np
import torch


def payload_bytes(value,seen=None):
    seen = set() if seen is None else seen
    if id(value) in seen:
        return 0
    seen.add(id(value))
    if isinstance(value,torch.Tensor):
        if value.device.type!='cpu':
            raise ValueError('Q3驻留缓存只能保留CPU载荷')
        storage = value.untyped_storage()
        key = ('torch',storage.data_ptr())
        amount = 0 if key in seen else storage.nbytes()
        seen.add(key)
        return sys.getsizeof(value)+amount
    if hasattr(value,'resident_bytes'):
        return sys.getsizeof(value)+int(value.resident_bytes)
    if isinstance(value,np.ndarray):
        base = value
        while isinstance(base.base,np.ndarray):
            base = base.base
        key = ('numpy',id(base))
        amount = 0 if key in seen else base.nbytes
        seen.add(key)
        return 128+int(amount)
    if isinstance(value,dict):
        return sys.getsizeof(value)+sum(payload_bytes(k,seen)+payload_bytes(v,seen) for k,v in value.items())
    if isinstance(value,(tuple,list)):
        return sys.getsizeof(value)+sum(payload_bytes(v,seen) for v in value)
    return sys.getsizeof(value)


class RetainedPayload:
    def __init__(self,guard,value,purpose,*,required=True,release=None):
        self.value,self.lease = None,None
        self.nbytes = payload_bytes(value)
        lease = guard.client.reserve(self.nbytes,purpose=purpose,wait=False)
        ticket = lease.__enter__()
        if ticket is None and release is not None:
            lease.__exit__(None,None,None)
            release()
            lease = guard.client.reserve(self.nbytes,purpose=purpose,wait=False)
            ticket = lease.__enter__()
        if ticket is None:
            lease.__exit__(None,None,None)
            if required:
                raise MemoryError(f'{purpose}驻留需要独立额度{self.nbytes}字节，当前额度不足')
            return
        self.value,self.lease = value,lease

    def close(self):
        self.value = None
        if self.lease is not None:
            lease,self.lease = self.lease,None
            lease.__exit__(None,None,None)
