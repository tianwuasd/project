# 2026-12-13｜先心代码助手2-2｜诊断CPU线程消费宿主会话中的真实子额度。
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
import math

from filelock import FileLock

from ...acceleration.blocks import BlockExecution
from ...acceleration.host import host_capacity
from ...acceleration.memory import alive,identity,same_process
from ...acceleration.registry import active_peers
from ...artifacts.store import write_json
from ...observability.events import event


def preparation_options(values):
    # 2026-11-29，模型未提供，先心代码助手1-2：默认块上限跟随公共内存预算。
    defaults = dict(enabled=True,max_threads=None,block_bytes=2*2**30,
                    max_block_bytes=None,growth_seconds=2.)
    if not isinstance(values,dict) or set(values)-defaults.keys():
        raise ValueError('Q的CPU准备配置字段无效')
    value = {**defaults,**values}
    if type(value['enabled']) is not bool or (value['max_threads'] is not None and
            (type(value['max_threads']) is not int or value['max_threads']<1)):
        raise ValueError('Q准备线程上限必须为空或正整数')
    if type(value['block_bytes']) is not int or value['block_bytes']<1 or (
            value['max_block_bytes'] is not None and (type(value['max_block_bytes']) is not int or
            value['max_block_bytes']<value['block_bytes'])) or (
            type(value['growth_seconds']) not in (int,float) or not math.isfinite(value['growth_seconds']) or value['growth_seconds']<=0):
        raise ValueError('Q准备块预算及增长间隔无效')
    return value


class ModelCPU:
    def __init__(self,workspace):
        self.workspace = workspace
        self.member = identity()
        self.owner = workspace.guard.owner
        self.root = Path(workspace.config['work_root'])/'resources'
        self.slots,self.fair = 1,1

    def _change(self,wanted):
        handle = self.workspace.guard.client.handle
        if getattr(handle,'remote_resource',False):
            result = handle.call('cpu_slots',wanted=wanted)
            self.slots,self.fair,self.limit = result['slots'],result['fair'],result['limit']
            return result['granted']
        host_wait = self.workspace.config['resources'].get('host_max_wait')
        with FileLock(self.root/'.resource.lock',timeout=-1 if host_wait is None else min(5.,host_wait)):
            path = self.root/'active.json'
            rows = active_peers(path)
            own = next(r for r in rows if same_process(r,self.owner))
            handle = self.workspace.guard.client.handle
            with handle.condition:
                self.slots = max(1,handle.state['world'])
                base_slots = max(self.slots,handle.state['cpu_slots'])
                preparing = handle.state.get('q_preparation_ranks')
                if preparing is not None:
                    self.slots = max(1,len(preparing))
            claims = [r for r in own.get('model_cpu_claims',[]) if alive(r) and not same_process(r,self.member)]
            facts = host_capacity()
            cores = max(0,math.floor(facts['cores']*self.workspace.config['resources']['cpu_fraction'])-
                        sum(r['cpu_slots'] for r in rows if r is not own))
            self.fair = max(0,cores//self.slots)
            spare = max(0,cores-base_slots-sum(max(0,r['threads']-1) for r in claims)+1)
            self.limit = min(self.fair,spare)
            granted = min(wanted,self.limit)
            if wanted:
                claims.append(dict(self.member,threads=granted))
            own['model_cpu_claims'] = claims
            own['cpu_slots'] = base_slots+sum(max(0,r['threads']-1) for r in claims)
            write_json(path,rows,durable=False)
            return granted

    def request(self,wanted):
        return self._change(wanted)

    def shrink(self,granted):
        handle = self.workspace.guard.client.handle
        if getattr(handle,'remote_resource',False):
            handle.call('cpu_slots',wanted=granted,shrink=True)
            return
        host_wait = self.workspace.config['resources'].get('host_max_wait')
        with FileLock(self.root/'.resource.lock',timeout=-1 if host_wait is None else min(5.,host_wait)):
            path = self.root/'active.json'
            rows = active_peers(path)
            own = next(r for r in rows if same_process(r,self.owner))
            claims = own['model_cpu_claims']
            claim = next(r for r in claims if same_process(r,self.member))
            if not 0<=granted<=claim['threads']:
                raise ValueError('Q准备只能缩减已获准的CPU额度')
            claim['threads'] = granted
            own['model_cpu_claims'] = claims
            handle = self.workspace.guard.client.handle
            with handle.condition:
                base_slots = max(1,handle.state['world'],handle.state['cpu_slots'])
            own['cpu_slots'] = base_slots+sum(max(0,r['threads']-1) for r in claims)
            write_json(path,rows,durable=False)

    def close(self):
        self._change(0)


class Preparation:
    expand_memory = True

    def __init__(self,config,guard,entry,stage=None):
        settings = preparation_options(config.get('cpu_preparation',{}))
        if guard.client.handle.resources.get('memory_policy') == 'shared_host_95':
            if settings['block_bytes'] > 4*2**30 or (settings['max_block_bytes'] is not None and settings['max_block_bytes'] > 4*2**30):
                raise ValueError('本批准备block_bytes/max_block_bytes不能超过4GiB')
            if settings['max_block_bytes'] is None:
                settings['max_block_bytes'] = 4*2**30
        elif settings['max_block_bytes'] is None:
            settings['max_block_bytes'] = guard.client.handle.state['project_limit_bytes']
        self.guard,self.case_id = guard,entry['case_id']
        self.entry = entry
        self.log_dir = Path(config['run_dir'])/stage if stage else Path(config['run_dir'])
        self.stage = stage or 'cpu_preparation'
        self.last_log,self.started = 0.,perf_counter()
        self.config = dict(guard.config,work_root=config.get('work_root') or config['run_dir'],
            preprocessing=dict(max_case_threads=settings['max_threads'] or 32,block_bytes=settings['block_bytes'],
                max_block_bytes=settings['max_block_bytes'],growth_seconds=settings['growth_seconds'],auto_blocks=True))
        self.executor = BlockExecution(self)
        self.executor.cpu = ModelCPU(self)

    def release_pages(self):
        from ...artifacts.cache import release_private_mapping
        import numpy as np
        flush = getattr(self.executor,'flush_output',None)
        if flush is not None:
            flush()
        for value in (self.entry['image'],self.entry.get('label')):
            if isinstance(value,np.memmap):
                release_private_mapping(value)
            elif hasattr(value,'release_pages'):
                value.release_pages()

    def report(self,phase,completed,total):
        now = perf_counter()
        if now-self.last_log>=15 or completed==total:
            event(self.log_dir,'q_cpu_preparation',case_id=self.case_id,phase=phase,
                model='q_route1',stage=self.stage,
                completed=completed,total=total,seconds=now-self.started,**self.executor.metrics())
            self.last_log = now

    def sections(self,shape,halo,operation,consume,per_voxel=512):
        from .training_inputs import grid_plan
        pending = deque([tuple(slice(0,n) for n in shape)])
        runner = self.executor
        runner._select_phase('q_prepare_blocks')
        done,total = 0,math.prod(shape)
        while pending:
            minimum = grid_plan((1,1,1),halo,runner.settings['max_block_bytes'],per_voxel)['minimum_workspace_bytes']
            threads,cap = runner._capacity(block_bytes=max(minimum,runner.bytes))
            _,free = runner._available()
            threads = min(threads,max(1,free//max(1,2*minimum)))
            cap = max(cap,minimum)
            if len(pending)==1:
                part = pending[0]
                sizes = tuple(s.stop-s.start for s in part)
                full = grid_plan(sizes,halo,runner.settings['max_block_bytes'],per_voxel)
                if full['extent']==sizes and full['workspace_bytes']<=free:
                    threads,cap = 1,full['workspace_bytes']
            jobs = []
            for _ in range(threads):
                if not pending:
                    break
                part = pending.popleft()
                sizes = tuple(s.stop-s.start for s in part)
                plan = grid_plan(sizes,halo,cap,per_voxel)
                section = tuple(slice(s.start,s.start+n) for s,n in zip(part,plan['extent']))
                for axis in reversed(range(3)):
                    rest = tuple(slice(s.start,section[i].stop) if i<axis else
                        slice(section[i].stop,s.stop) if i==axis else s for i,s in enumerate(part))
                    if all(s.stop>s.start for s in rest):
                        pending.appendleft(rest)
                jobs.append((section,plan['workspace_bytes'],math.prod(plan['extent'])))
            if not runner._apply(jobs,operation,'q_prepare_blocks',consume):
                pending.extendleft(job[0] for job in reversed(jobs))
                runner.wanted = max(1,len(jobs)//2)
                runner.bytes = max(minimum,min(runner.bytes,max(job[1] for job in jobs)//2))
                if len(jobs)==1 and jobs[0][1]<=minimum:
                    with self.guard.admit(minimum,label='q_prepare_minimum') as ready:
                        if ready is None:
                            raise InterruptedError('Q准备等待已取消')
                continue
            done += sum(job[2] for job in jobs)
            self.release_pages()
            self.guard.client.release_idle_grant(purpose='q_prepare_blocks_completed',wait=False)
            self.report('blocks',done,total)

    def map(self,items,amount,operation,consume):
        pending = deque(items)
        runner = self.executor
        runner._select_phase('q_prepare_items')
        total,done = len(pending),0
        if amount*total<=64*2**20:
            began = perf_counter()
            with self.guard.admit(amount,label='q_prepare_small_items') as ready:
                if ready is None:
                    raise InterruptedError('Q小任务准备已取消')
                for item in pending:
                    consume(item,operation(item))
            runner.current_threads = 1
            runner.peak_threads = max(runner.peak_threads,1)
            runner.completed += total
            runner.compute_seconds += perf_counter()-began
            runner.applied_bytes = amount
            runner.peak_job_bytes = max(runner.peak_job_bytes,amount)
            runner.peak_bytes = max(runner.peak_bytes,amount)
            self.release_pages()
            self.guard.client.release_idle_grant(purpose='q_prepare_small_items_completed',wait=False)
            self.report('small_items',total,total)
            return
        while pending:
            threads,cap = runner._capacity(block_bytes=amount)
            jobs = [(pending.popleft(),amount,1) for _ in range(min(threads,len(pending)))]
            if not runner._apply(jobs,operation,'q_prepare_items',consume):
                pending.extendleft(job[0] for job in reversed(jobs))
                runner.wanted = max(1,len(jobs)//2)
                if len(jobs)==1:
                    with self.guard.admit(amount,label='q_prepare_item') as ready:
                        if ready is None:
                            raise InterruptedError('Q局部准备等待已取消')
                continue
            done += len(jobs)
            self.release_pages()
            self.guard.client.release_idle_grant(purpose='q_prepare_items_completed',wait=False)
            self.report('items',done,total)


@contextmanager
def preparation(config,guard,entry,stage=None):
    settings = preparation_options(config.get('cpu_preparation',{}))
    if guard is None or not settings['enabled']:
        yield None
        return
    runtime = Preparation(config,guard,entry,stage)
    try:
        yield runtime
    finally:
        runtime.executor.close()


def prepare_candidates(bundle,dataset,names,rank,world,gate,device,resume_records=None):
    from ..execution import all_states
    from .local_cache import disk_plan
    from ...artifacts.store import digest
    gate.start(rank,'q-candidates',[0]*world,device)
    if bundle.stage=='local':
        ordered = sorted(names,key=lambda name:(-disk_plan(
            dataset.source.cases[name]['shape_czyx'][1:],bundle.spec['patch'][0])['peak_bytes'],names.index(name)))
        gate.ready.wait(rank,'q-candidate-order:'+digest(ordered))
        dataset.mode = 'candidate_shard'
        dataset.position = 0
        records = []
        if resume_records is not None:
            from .sampling import CandidateRecord
            if any(row['case'] not in names for row in resume_records):
                raise ValueError('恢复候选包含训练名单外病例')
            gate.ready.wait(rank,'q-candidate-restored:'+digest(resume_records))
            if rank==0:
                records = [CandidateRecord(**row) for row in resume_records]
            event(gate.root,'q_candidates_restored',rank=rank,records=len(resume_records),cases=len(names))
        while (index:=gate.claim_case(rank,len(ordered))) is not None:
            name = ordered[index]
            event(gate.root,'q_candidate_claimed',rank=rank,case_id=name,index=index,total=len(ordered))
            if resume_records is None:
                records.extend(bundle.prepare_training(dataset,[name],build_sampler=False))
            else:
                entry = dataset.get(name)
                bundle.frozen(entry)
                bundle.clear_frozen()
                event(gate.root,'q_frozen_case_ready',rank=rank,case_id=name,index=index,total=len(ordered))
        bundle.clear_frozen()
    gate.finish(rank,'q-candidates',device)
    if bundle.stage=='local':
        if gate.next_case.value!=len(names) or sum(gate.quotas)!=len(names):
            raise RuntimeError('动态候选队列没有完整分派病例')
        bundle.set_training_records([record for part in all_states(records) for record in part],names)
    dataset.mode = 'candidates'
