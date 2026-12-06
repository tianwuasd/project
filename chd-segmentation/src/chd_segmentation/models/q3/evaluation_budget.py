from contextlib import contextmanager
from pathlib import Path
import math

import yaml
from yaml import events as ev

from ...acceleration.limits import raw_capacity
from .references import review_reference
from .resources import exported_bytes


@contextmanager
def evaluation_session(config,path):
    from ...acceleration import ResourceDemand,ResourceSession,RuntimeRequest
    from ...acceleration.legacy import SessionGuard
    resources = dict(config['resources'],device='cpu',cpu_processes=1,gpu_ids=None,
                     max_wait=config['resources']['wait_seconds'])
    
    request = RuntimeRequest(str(path),'q3_evaluation',Path(config['work_root'])/'resources',config['run_dir'],resources,
                             ResourceDemand(fixed_bytes=32*2**20,cpu_slots=1))
    with ResourceSession(request) as session,SessionGuard(session.handle) as guard:
        guard.checkpoint()
        yield guard


def evaluation_capacity(guard):
    h = guard.client.handle
    facts = guard.client.snapshot().host
    with h.condition:
        occupied = h.state['workspace_capacity']+h.state['fixed_rss']+h.state['reserved']
    return max(0,raw_capacity(h.resources,facts,occupied)-1)


def evaluation_boundary(guard):
    # 生产评价入口已持有参考解析的正字节预留，内部读取仅检查实际压力。
    guard.check_active()


class ReferenceStream:
    def __init__(self,source,budget,boundary):
        self.source,self.budget,self.boundary = source,budget,boundary
        self.token_start = 0

    def read(self,size):
        self.boundary()
        if self.source.tell()-self.token_start>self.budget//32:
            raise MemoryError('独立参考的单个字段超过解析额度，无法核实该病例分母')
        return self.source.read(min(size,4096))


class CaseLoader(yaml.SafeLoader):
    def __init__(self,stream,budget):
        self.input_stream,self.limit,self.used = stream,budget,0
        super().__init__(stream)

    def compose_node(self,parent,index):
        event = self.peek_event()
        self.input_stream.token_start = self.input_stream.source.tell()
        self.used += 1536+32*len(event.value) if isinstance(event,ev.ScalarEvent) else 2048
        if self.used>self.limit:
            raise MemoryError('单病例独立参考与仍引用的 YAML 锚点超过额度，病例分母未发布')
        return super().compose_node(parent,index)

    def expect(self,kind):
        event = self.get_event()
        if not isinstance(event,kind):
            raise ValueError('独立参考的文档或病例集合形状无效')
        self.input_stream.token_start = self.input_stream.source.tell()
        return event

    def read_value(self):
        return self.construct_document(self.compose_node(None,None))

    def skip_value(self):
        depth = 0
        while True:
            event = self.peek_event()
            if getattr(event,'anchor',None) and not isinstance(event,ev.AliasEvent):
                self.compose_node(None,None)
            else:
                event = self.get_event()
                depth += isinstance(event,(ev.SequenceStartEvent,ev.MappingStartEvent))
                depth -= isinstance(event,(ev.SequenceEndEvent,ev.MappingEndEvent))
                self.input_stream.token_start = self.input_stream.source.tell()
            if not depth:
                return

    def retain_anchors(self):
        pending = list(self.anchors.values())
        visited = set()
        self.used = 0
        while pending:
            node = pending.pop()
            if id(node) in visited:
                continue
            visited.add(id(node))
            self.used += 2048
            if isinstance(node,yaml.ScalarNode):
                self.used += 32*len(node.value)
            elif isinstance(node,yaml.MappingNode):
                pending.extend(child for pair in node.value for child in pair)
            else:
                pending.extend(node.value)
            if self.used>self.limit:
                raise MemoryError('跨病例 YAML 锚点超过评价参考额度')


def reference_rows(path,wanted,guard,budget):
    if path is None:
        return
    with Path(path).open('rb') as source:
        loader = CaseLoader(ReferenceStream(source,budget,lambda:evaluation_boundary(guard)),budget)
        try:
            loader.expect(ev.StreamStartEvent)
            loader.expect(ev.DocumentStartEvent)
            loader.expect(ev.MappingStartEvent)
            header,seen,collections = {},set(),set()
            while not loader.check_event(ev.MappingEndEvent):
                key = loader.read_value()
                if key in collections:
                    raise ValueError('独立参考重复顶层字段')
                collections.add(key)
                if key!='cases':
                    value = loader.read_value()
                    if key in ('schema','space'):
                        header[key] = value
                    del value
                    loader.retain_anchors()
                    continue
                loader.expect(ev.MappingStartEvent)
                while not loader.check_event(ev.MappingEndEvent):
                    loader.retain_anchors()
                    name = loader.read_value()
                    if not isinstance(name,str) or name in seen:
                        raise ValueError('独立参考病例名称无效或重复')
                    if name not in wanted:
                        loader.skip_value()
                        continue
                    seen.add(name)
                    row = loader.read_value()
                    if not isinstance(row,dict):
                        raise ValueError('独立病例参考需要字段映射')
                    yield name,review_reference(row)
                    del row
                loader.expect(ev.MappingEndEvent)
                loader.retain_anchors()
            loader.expect(ev.MappingEndEvent)
            loader.expect(ev.DocumentEndEvent)
            loader.expect(ev.StreamEndEvent)
            if header!={'schema':'q3-independent-1','space':'RAS_mm'} or 'cases' not in collections:
                raise ValueError('独立参考版本、坐标单位或病例集合无效')
        finally:
            loader.dispose()


def matching_bytes(evidence,reference,tolerance):
    counts = [len(v) for v in (evidence['edges'],evidence['merged_branches'],
        reference.get('edges',[]),reference.get('branches',[]))]
    longest = max((len(b.get('points_mm',[])) for b in reference.get('branches',[])),default=0)
    predicted = max((len(b['points_mm']) for b in evidence['merged_branches']),default=0)
    total = 256*(sum(counts)+2)**2+128*longest*predicted
    step = tolerance/2
    if not math.isfinite(step) or step<=0:
        raise ValueError('路径匹配需要有限正毫米容差')
    def arc(points):
        return sum(math.dist(a,b) for a,b in zip(points,points[1:]))
    # 拼接分支与走廊时，已接受的连接间距最多为一个匹配容差。
    branch_arc = max((arc(b['points_mm']) for b in evidence['merged_branches']),default=0.)
    corridor_arc = max((arc(e['path_mm']) for e in evidence['edges']),default=0.)
    ref_arc = max((arc(b.get('points_mm',[])) for b in reference.get('branches',[])),default=0.)
    ref_arc = max(ref_arc,max((arc(r.get('source_path_mm',[])) for r in reference.get('edges',[])),default=0.))
    expansions = (branch_arc+corridor_arc+tolerance)/step,ref_arc/step
    if not all(math.isfinite(n) for n in expansions):
        return math.inf
    total += 512*sum(math.ceil(n)+1 for n in expansions)
    if 'baseline' in evidence:
        total += matching_bytes(evidence['baseline'],reference,tolerance)
    return total


def unavailable(reference,settings,why):
    from .endpoints import independent_inventory,branch_readout
    ids,_,_,incomplete,unassigned = independent_inventory(reference,reference.get('edges',[]))
    known = [k for k in ids if k not in incomplete]
    limited = why.endswith('_memory_limit')
    result = branch_readout(0,len(ids),len(incomplete),len(known) if limited else 0)
    result.update(matched={},missed=[] if limited else known,unverified=incomplete,
        resource_limited_branches=known if limited else [],unassigned_reference_outlets=unassigned,
        prediction_limits={k:[dict(reasons=[why])] for k in known})
    return dict(anomalous_branch_recall=result,prediction_status=why,disease_results=[
        *reference.get('unresolved_diseases',[]),*(dict(rule=d['rule'],reference=d['positive'],prediction=None)
        for d in reference.get('diseases',[]))])


def evaluate_bounded(references,rows,records,paths,settings,keys,guard,budget,route,schema):
    from ...artifacts.store import read_json
    from .evidence import evaluate_evidence
    wanted = {r['case_id'] for r in rows}
    evidence_rows = {}
    used = 0
    def evaluate_one(name,reference):
        if name not in keys:
            return unavailable(reference,settings,'missing_case_prediction')
        receipt = records[name]
        path = paths.path(receipt['q3_evidence_file'])
        check = guard.checkpoint
        required = [path,paths.path(receipt['file'])]
        if 'baseline_file' in receipt:
            required.append(paths.path(receipt['baseline_file']))
        if any(not filename.is_file() for filename in required):
            raise FileNotFoundError('病例证据或对应掩膜文件缺失')
        check()
        parsed = 2**20+path.stat().st_size*64
        if used+parsed>budget:
            return unavailable(reference,settings,'case_parse_memory_limit')
        evidence = read_json(path)
        for arm in [evidence]+([evidence['baseline']] if 'experiment' in evidence else []):
            if references is not None and arm.get('coordinates',{}).get('space')=='author_local_mm':
                raise ValueError('作者工作坐标预测不能直接与独立RAS毫米参考评价')
            if (arm.get('case_id')!=name or arm.get('route')!=route or arm.get('rules_version')!=settings['rules_version']
                    or arm.get('evidence_schema')!=schema):
                raise ValueError('病例或实验基线的路线、证据版本、病例身份不符')
        if used+parsed+matching_bytes(evidence,reference,settings['match_mm'])>budget:
            return unavailable(reference,settings,'case_matching_memory_limit')
        return evaluate_evidence(evidence,reference,settings)
    for name,reference in reference_rows(references,wanted,guard,budget//4):
        row = evaluate_one(name,reference)
        n = exported_bytes(row)
        if used+n>budget//2:
            row = unavailable(reference,settings,'cohort_result_memory_limit' if name in keys else 'missing_case_prediction')
            n = exported_bytes(row)
        if used+n>budget:
            raise MemoryError('独立分母和不可评价原因超过队列额度')
        evidence_rows[name] = row
        used += n
    for name in sorted(wanted-evidence_rows.keys()):
        row = evaluate_one(name,{})
        n = exported_bytes(row)
        if used+n>budget//2:
            row = unavailable({},settings,'cohort_result_memory_limit' if name in keys else 'missing_case_prediction')
            n = exported_bytes(row)
        if used+n>budget:
            raise MemoryError('队列索引超过准入额度')
        evidence_rows[name] = row
        used += n
    return evidence_rows
