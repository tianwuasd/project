import math


def memory_wait_limit(resources):
    limit = resources.get('max_wait')
    if resources.get('memory_policy') == 'shared_host_95':
        waits = [value for value in (resources.get('memory_wait_seconds',30.),limit,resources.get('host_max_wait'))
                 if value is not None]
        return min(waits) if waits else None
    return limit


def reserve_margin(required_bytes, budget_bytes, preferred_fraction=.5):
    if required_bytes < 0 or not math.isfinite(preferred_fraction) or preferred_fraction < 0:
        raise ValueError('原始内存需求和额外缓冲比例必须有效且非负')
    required = int(required_bytes)
    requested = math.ceil(required * (1 + preferred_fraction))
    reserved = max(required, min(requested, max(0, int(budget_bytes))))
    return dict(raw_required_bytes=required, memory_bytes=reserved,
                requested_memory_bytes=requested, margin_bytes=reserved-required,
                requested_memory_margin_fraction=preferred_fraction,
                memory_margin_fraction=(reserved-required)/required if required else 0.,
                admitted=required <= budget_bytes)


def raw_capacity(resources, facts, occupied_bytes=0):
    if resources.get('memory_policy') == 'shared_host_95':
        return max(0,memory_ceiling(resources,facts)-int(occupied_bytes))
    limit = min(memory_ceiling(resources, facts),
                facts['total_bytes']-resources.get('reserve_ram_bytes', 4*2**30))
    return max(0, int(limit)-int(occupied_bytes))


def host_fraction(resources):
    if resources.get('memory_policy') == 'shared_host_95':
        return .95
    maximum = 1. if resources.get('technical_cpu', False) and resources.get('device') == 'cpu' and not resources.get('memory_burst',False) else .95
    return min(maximum, resources.get('ram_fraction', .8))


def burst_safety(resources, facts):
    return (max(resources.get('reserve_ram_bytes',4*2**30),int(facts['total_bytes']*.02))
            if resources.get('memory_burst',False) else 0)


def memory_ceiling(resources, facts):
    if resources.get('memory_policy') == 'shared_host_95':
        return min(int(facts['host_total_bytes']*.95),int(facts['total_bytes']))
    host_limit = int(facts['total_bytes']*host_fraction(resources))
    if resources.get('memory_policy') == 'host_fraction' or resources.get('memory_burst',False):
        return host_limit
    return min(host_limit, 100_000_000_000, resources.get('memory_limit_bytes', 100_000_000_000))


def project_usage(records, resources):
    host_fraction = resources.get('memory_policy') in ('host_fraction','shared_host_95') or resources.get('memory_burst',False)
    return sum(max(row.get('ram_bytes', 0), row.get('rss_bytes', 0)) for row in records
               if host_fraction or row.get('memory_policy') not in ('host_fraction','shared_host_95'))
