# 2026-11-29｜GPT-6｜代码助手2｜L1顺序归一化与压力触发的映射回收。
from contextlib import contextmanager

from ....prediction.workspace import PredictionWorkspace


class LandmarkWorkspace(PredictionWorkspace):
    sequential_normalization = True

    def release(self,*extra):
        if self.guard is not None and self.guard.client.snapshot().paused:
            self.pressure_release(*extra)

    def pressure_release(self,*extra):
        return super().release(*extra)

    @contextmanager
    def boundary(self):
        if self.held_cases:
            self.wait_reserved()
            yield
        elif self.guard is None:
            yield
        else:
            with self.guard.admit(0,label='l1_prediction_block',release=self.pressure_release) as ready:
                if ready is None:
                    raise InterruptedError('L1分块预测等待已取消')
                yield
