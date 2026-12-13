# 2026-12-13｜先心代码助手2-2｜两例诊断身份、原分组保护及阶段凭据。
from pathlib import Path
import re

from filelock import FileLock

from ...artifacts.store import digest,file_digest,read_json,write_json


PROTOCOL = 'q3-ab-smoke-v1'
SCOPE = 'q3_diagnostic'
PREPARE_SCOPE = 'q3_cpu_preparation'
STAGES = ('prepare','localizer','local','resume','predict','evaluate')
UPDATES = {'localizer':1,'local':2}
WORLD = {'prepare':1,'localizer':2,'local':2,'resume':2,'predict':1,'evaluate':1}
MODEL_BYTES = 2**30


def capsule(value):
    fields = {'protocol','job','root','case_a','case_b','prepared_identity','groups_sha256'}
    if (not isinstance(value,dict) or set(value) not in (fields,fields|{'operation'}) or
            'operation' in value and value['operation']!='prepare' or value['protocol']!=PROTOCOL):
        raise ValueError('Q3两例诊断身份字段或协议无效')
    if not isinstance(value['job'],str) or not re.fullmatch(r'q3-[a-f0-9]{32}',value['job']):
        raise ValueError('Q3诊断job需要独立的32位随机标识')
    if any(not isinstance(value[k],str) or not value[k] for k in ('root','case_a','case_b','prepared_identity')):
        raise ValueError('Q3诊断路径、选例与原准备身份必须完整')
    if value['case_a']==value['case_b'] or not re.fullmatch(r'[a-f0-9]{64}',value['groups_sha256']):
        raise ValueError('Q3诊断选例必须不同，原分组摘要须为SHA256')
    root = Path(value['root'])
    if not root.is_absolute() or root.name!=value['job'] or root.resolve()!=root:
        raise ValueError('Q3诊断根必须为与job对应的规范绝对路径')
    return dict(value)


def permitted_stages(check):
    return ('prepare',) if capsule(check).get('operation')=='prepare' else STAGES


def identity(config):
    value = config.get('q3_check')
    return capsule(value) if value is not None else None


def configure(config):
    check = identity(config)
    if check is None:
        return
    if (config.get('technical') is not False or config.get('model')!='q_route1' or
            config.get('q3',{}).get('route')!='Q3-A' or
            config.get('q3',{}).get('parent_source')!='external' or
            config.get('localizer',{}).get('mode')!='landmark_l1' or
            config['localizer'].get('max_input_size')!=128 or
            config.get('accumulation')!=4 or config.get('patch')!=128 or config.get('local_size')!=128 or
            config.get('precision')!='fp32' or config.get('resume_budget')):
        raise ValueError('两例诊断需要原正式输入、Q3-A/L1有界128、FP32及原全局累积4')
    if check.get('operation')=='prepare' and (
            config.get('device')!='cpu' or config.get('distributed_backend') is not None or
            config.get('execution',{}).get('cpu_processes')!=1 or config['execution'].get('gpu_ids') is not None or
            config['execution'].get('gpu_count')!=1 or config['execution'].get('min_gpus') is not None):
        raise ValueError('独立CPU准备需要单CPU进程、空GPU候选及无分布式后端')
    root = Path(check['root'])/'work'
    for key in ('run_dir','work_root','attempt_ledger'):
        path = Path(config[key]) if config.get(key) else None
        if path is None or path.resolve()!=path or not path.is_relative_to(root):
            raise ValueError('Q3诊断写入路径须位于本job/work内：'+key)
    if config.get('prepared_cache',{}).get('cleanup_after_training') is not False:
        raise ValueError('Q3诊断缓存必须保留至本次完整检查结束后统一清理')
    locator = Path(config['parents']['localizer'])
    if locator!=Path(config['run_dir'])/'localizer/latest.pt':
        raise ValueError('诊断局部阶段必须引用同job定位器latest，不允许冒充best')


def selected(config,prepared,groups,stage):
    check = identity(config)
    if check is None:
        raise ValueError('缺少明确的Q3诊断身份')
    if (prepared['scope']!='formal' or prepared.get('partial') or
            prepared['identity']!=check['prepared_identity'] or prepared['technical'].get('roi_xyz')):
        raise ValueError('两例诊断必须保留原完整正式准备描述及原图范围')
    if check['case_a'] not in groups['A'] or check['case_b'] not in groups['B']:
        raise ValueError('两例诊断选例必须分别属于原冻结A和B组')
    if file_digest(config['groups'])!=check['groups_sha256']:
        raise ValueError('Q3诊断原冻结分组文件发生变化')
    if stage not in ('localizer','local','prediction','evaluation'):
        raise ValueError('诊断不训练或重建r2基座')
    return [check['case_a'] if stage=='localizer' else check['case_b']]


def require_checkpoint(state,expected=None,*,stage=None):
    if (expected is not None and capsule(expected).get('operation')=='prepare' or
            any(isinstance(check,dict) and check.get('operation')=='prepare'
                for check in (state.get('q3_check'),state.get('config',{}).get('q3_check')))):
        raise ValueError('独立CPU准备身份不能创建、恢复或消费训练检查点')
    actual = state.get('q3_check')
    nested = state.get('config',{}).get('q3_check')
    if actual is None and nested is None and state.get('scope')!=SCOPE:
        if expected is not None:
            raise ValueError('诊断阶段要求同job诊断检查点')
        return
    if expected is None:
        raise ValueError('正式入口拒绝Q3诊断制品')
    check = capsule(expected)
    if actual!=check or nested!=check or state.get('scope')!=SCOPE:
        raise ValueError('诊断检查点的job、配置和scope身份不一致')
    current = state.get('stage')
    if current not in UPDATES or stage is not None and current!=stage:
        raise ValueError('诊断检查点阶段不同')
    if state.get('best') is not None or state.get('selection') is not None or state.get('pending_validation') is not None:
        raise ValueError('诊断检查点不能带有best选择或C组待验证状态')
    if any('validation_loss' in row for row in state.get('history',[])):
        raise ValueError('两例诊断不得包含C组验证或选模历史')
    if (type(state.get('update')) is not int or not 0<=state['update']<=UPDATES[current] or
            state.get('training_cases')!=[check['case_a'] if current=='localizer' else check['case_b']]):
        raise ValueError('诊断检查点更新数或实际消费名单不符')


def mark_checkpoint(state,config):
    check = identity(config)
    if check is None:
        require_checkpoint(state)
    if check is not None:
        state = dict(state,scope=SCOPE,q3_check=check)
        require_checkpoint(state,check)
        size = lambda values: sum(value.numel()*value.element_size() for value in values.values())
        model_bytes = size(state['model'])
        if model_bytes>MODEL_BYTES:
            raise MemoryError('诊断模型张量超过单模型1GiB的产物预算')
        parents = state.get('parent_models',{})
        if parents:
            if size(parents['localizer']['model'])>MODEL_BYTES or size(parents['base']['model'])>Path(config['parents']['base']).stat().st_size:
                raise MemoryError('诊断固定父模型超过已核定产物预算')
        optimizer = state['optimizer']['state']
        optimizer_bytes = sum(value.numel()*value.element_size() for row in optimizer.values()
                              for value in row.values() if hasattr(value,'element_size'))
        if optimizer_bytes>2*model_bytes+64*2**20:
            raise MemoryError('诊断优化器张量超过AdamW产物预算')
    return state


def scope(config,prepared):
    check = identity(config)
    return (PREPARE_SCOPE if check.get('operation')=='prepare' else SCOPE) if check is not None else prepared['scope']


class AttemptLedger:
    def __init__(self,config):
        self.check = identity(config)
        if self.check is None:
            raise ValueError('诊断尝试台账缺少job身份')
        self.path = Path(config['attempt_ledger'])

    def limits(self):
        if self.check.get('operation')=='prepare':
            return dict(total_limit=0,stage_limits={})
        return dict(total_limit=3,stage_limits=dict(q_localizer=1,q_local=2))

    def read(self):
        state = read_json(self.path)
        if state.get('q3_check')!=self.check or state.get('limits')!=self.limits():
            raise ValueError('诊断尝试台账来源或批准上限不同')
        rows = state['attempts']
        if len(rows)>self.limits()['total_limit'] or any(row['stage'] not in self.limits()['stage_limits'] for row in rows):
            raise ValueError('诊断尝试记录超出阶段范围')
        for stage,limit in self.limits()['stage_limits'].items():
            if sum(row['stage']==stage for row in rows)>limit:
                raise ValueError('诊断累计尝试超出阶段上限')
        return state

    def claim(self,stage):
        with FileLock(str(self.path)+'.lock',timeout=0):
            state = self.read()
            limits = self.limits()
            if stage not in limits['stage_limits'] or len(state['attempts'])>=limits['total_limit'] or sum(
                    row['stage']==stage for row in state['attempts'])>=limits['stage_limits'][stage]:
                raise RuntimeError('诊断尝试额度已耗尽，失败与空监督尝试均不重试')
            number = len(state['attempts'])+1
            state['attempts'].append(dict(stage=stage,number=number,outcome='running'))
            write_json(self.path,state)
            return number

    def finish(self,stage,number,outcome):
        if outcome not in ('successful','failed','interrupted','skipped'):
            raise ValueError('诊断尝试结算状态无效')
        with FileLock(str(self.path)+'.lock',timeout=0):
            state = self.read()
            rows = [row for row in state['attempts'] if row['stage']==stage and row['number']==number]
            if len(rows)!=1 or rows[0]['outcome']!='running':
                raise ValueError('诊断尝试未领取或已结算')
            rows[0]['outcome'] = outcome
            write_json(self.path,state)


def stage_receipt(check,stage,**facts):
    check = capsule(check)
    if stage not in permitted_stages(check):
        raise ValueError('Q3阶段不属于本次明确批准的操作')
    current_scope = PREPARE_SCOPE if check.get('operation')=='prepare' else SCOPE
    result = dict(protocol=PROTOCOL,scope=current_scope,job=check['job'],stage=stage,
                  diagnostic_identity=digest(check),independent_effect=False)
    if check.get('operation')=='prepare':
        result['operation'] = 'prepare'
    if any(result[key]!=facts[key] for key in result.keys() & facts.keys()):
        raise ValueError('阶段凭据不能覆盖固定诊断身份')
    result.update(facts)
    return result
