# 2026-12-13｜先心代码助手2-2｜A/B诊断单独结算原全局累积量的三次尝试。
from contextvars import ContextVar
from functools import wraps
import os
from pathlib import Path
import sys


_pending = ContextVar('training_attempts', default=None)


def is_technical(config):
    return config.get('technical') is True or config.get('scope') == 'technical' or config.get('q3_check') is not None


def diagnostic_limit(config):
    limit = config.get('technical_update_limit', 2)
    if type(limit) is not int or limit not in (2, 3):
        raise ValueError('technical_update_limit只允许2或3')
    if 'technical_update_limit' in config:
        if (config.get('technical') is not True or config.get('model') != 'q_route1' or
                not isinstance(config.get('q3'), dict) or config['q3'].get('route') != 'Q3-A' or
                config.get('localizer', {}).get('mode') != 'landmark_l1' or
                config.get('precision') != 'fp32' or config.get('distributed_backend') != 'nccl' or
                config.get('accumulation') != 2 or config.get('patch') != 128 or config.get('local_size') != 128):
            raise ValueError('显式诊断限额需要Q3-A/L1、technical、NCCL、FP32、128读取及全局累积2')
    return limit


def diagnostic_budget(config, stage):
    if 'technical_update_limit' not in config:
        return None
    limit = diagnostic_limit(config)
    if stage != 'local' or config.get('updates') != limit or config.get('resume_budget'):
        raise ValueError('独立诊断仅允许local阶段固定总预算，恢复不得改变预算')
    ledger = tool_ledger(config)
    if not config.get('attempt_ledger') or Path(config['attempt_ledger']).resolve() != ledger.path.resolve():
        raise ValueError('诊断配置与环境必须指定同一attempt_ledger')
    limits, state = ledger.limits(), ledger.read()
    key = tool_stage(config, stage)
    expected = {name: (limit if name == key else 0) for name in limits['stage_limits']}
    if limits['total_limit'] != limit or limits['stage_limits'] != expected:
        raise ValueError('诊断需要独立批准的local尝试台账，其余阶段为0，总额等于technical_update_limit')
    if any(row['stage'] != key for row in state['attempts']):
        raise ValueError('独立诊断台账包含其他阶段尝试')
    return dict(ledger_path=str(ledger.path.resolve()), run_id=state['run_id'],
                stage=key, total_limit=limit, stage_limits=expected)


def tool_ledger(config):
    if config.get('q3_check') is not None:
        from ..models.q3.check_protocol import AttemptLedger
        return AttemptLedger(config)
    root = os.environ.get('CHD_MINI_TOOL_ROOT')
    path = os.environ.get('CHD_MINI_ATTEMPT_LEDGER', config.get('attempt_ledger'))
    if not root or not path:
        raise ValueError('技术训练需要CHD_MINI_TOOL_ROOT和统一CHD_MINI_ATTEMPT_LEDGER')
    source = str(Path(root).resolve()/'src')
    if source not in sys.path:
        sys.path.insert(0, source)
    from chd_mini.attempts import AttemptLedger
    return AttemptLedger(path)


def tool_stage(config, stage):
    expected = ('q_'+stage if config['model'] == 'q_route1' else
                'med_sequence' if config['model'] == 'medsam2' else 'stu')
    if os.environ.get('CHD_MINI_STAGE', expected) != expected:
        raise ValueError('监督器与生产训练阶段不一致')
    return expected


def settle_attempts(function):
    @wraps(function)
    def execute(*args, **kwargs):
        token = _pending.set([])
        try:
            return function(*args, **kwargs)
        finally:
            # Python错误照常传播；强制退出的进程由监督器登记中断。
            outcome = 'failed' if sys.exc_info()[0] is not None else 'interrupted'
            for ledger, stage, number in _pending.get():
                ledger.finish(stage, number, outcome)
            _pending.reset(token)
    return execute


def remaining_attempts(config, stage):
    if not is_technical(config):
        return None
    ledger = tool_ledger(config)
    state, limits = ledger.read(), ledger.limits()
    key = tool_stage(config, stage)
    return max(0,min(limits['stage_limits'][key]-sum(row['stage']==key for row in state['attempts']),
        limits['total_limit']-len(state['attempts'])))


def claim_attempt(config, stage):
    if not is_technical(config):
        return None
    pending = _pending.get()
    if pending is None:
        raise RuntimeError('训练入口必须使用settle_attempts管理尝试结算')
    ledger, key = tool_ledger(config), tool_stage(config, stage)
    number = ledger.claim(key)
    pending.append((ledger, key, number))
    return number


def finish_attempt(config, stage, number, outcome='successful'):
    if not is_technical(config):
        return
    pending = _pending.get()
    if pending is None:
        raise RuntimeError('训练尝试结算缺少入口上下文')
    key = tool_stage(config, stage)
    entries = [item for item in pending if item[1:] == (key, number)]
    if len(entries) != 1:
        raise ValueError('训练尝试未领取或已结算')
    entries[0][0].finish(key, number, outcome)
    pending.remove(entries[0])
