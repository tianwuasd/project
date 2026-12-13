# 2026-12-13｜先心代码助手1-2｜两例检查专用宿主调度入口，仅随审核过的 Git 代码使用
import argparse
from concurrent.futures import ThreadPoolExecutor, wait
import hashlib
from xml.etree import ElementTree
import json
from math import prod
import os
from pathlib import Path
import re
import signal
import select
import socket
import stat
import struct
import subprocess
import sys
import threading
import time
import traceback

BASE = Path(__file__).resolve().parents[3]
COURSE = BASE / "course/chd-segmentation"
ENV = BASE / "env/chd-segmentation/bin"
STAGES = ("prepare", "localizer", "local", "resume", "predict", "evaluate")
GPU_STAGES = frozenset(("localizer", "local", "resume", "predict"))
PROTOCOL = "q3-ab-smoke-v1"
VOX_PROTOCOL = "voxtell-frozen-test-dice-v1"
VOX_STAGE = "voxtell-evaluate"
VOX_EXPERIMENT = COURSE/"experiments/voxtell-imagechd-fold0-bf16-ddp2-v1"
VOX_CONFIG = VOX_EXPERIMENT/"config/voxtell_imagechd.yaml"
VOX_PREDICTIONS = VOX_EXPERIMENT/"finetuned-test"
LOG_LIMIT = 32 * 1024**2
FRAME = 256 * 1024


def requested_stages(plan):
    if "operation" not in plan and plan["protocol"] == PROTOCOL:
        return STAGES
    if plan.get("allowed", []) != []:
        raise ValueError("CPU 任务不能绑定显卡")
    if plan["protocol"] == PROTOCOL and plan.get("operation") == "prepare":
        if type(plan["min_free_mib"]) is not int or plan["min_free_mib"] != 0:
            raise ValueError("准备任务不使用显存")
        return ("prepare",)
    if plan["protocol"] == VOX_PROTOCOL and plan.get("operation") == VOX_STAGE:
        if (plan["job"] != "voxtell-eval-"+plan["runner_sha"][:8]
                or plan["cpus"] != 2 or plan["memory_bytes"] != 16*2**30
                or any(not re.fullmatch("[0-9a-f]{64}",plan[k])
                       for k in ("config_sha256","summary_sha256"))):
            raise ValueError("冻结评价计划与资源不符")
        return (VOX_STAGE,)
    raise ValueError("不支持的任务协议或操作")


def pull_log(channel, digest, offset, checksum):
    """只读挂载内的单次接收端。上一块落盘后才会带回新游标。"""
    with socket.socket(socket.AF_UNIX) as client:
        client.settimeout(5)
        client.connect(str(channel))
        client.sendall(struct.pack("!32sQ32s", bytes.fromhex(digest), offset, bytes.fromhex(checksum)))
        with client.makefile("rb") as stream:
            record = stream.read(FRAME+2)
        if not record or len(record)>FRAME+1 or record[:1] not in (b"D",b"F"):
            raise ValueError("日志帧无效")
        sys.stdout.buffer.write(record)


class LogStream:
    def __init__(self, root, digest):
        self.directory = root/"stream"
        self.directory.mkdir(mode=0o700)
        self.digest = bytes.fromhex(digest)
        self.received = self.acked = 0
        self.checksum = hashlib.sha256()
        self.failure = None
        self.finishing = threading.Event()
        self.abort = threading.Event()
        self.pending = bytearray()
        self.sent = 0

    def push(self, block):
        self.received += len(block)
        if self.received > LOG_LIMIT or len(self.pending)+len(block)>4*1024**2:
            raise BufferError("日志总量或待确认缓冲超限")
        self.pending.extend(block)

    def acknowledge(self, key, offset, sha, eof):
        if key != self.digest or offset != self.acked+self.sent:
            raise PermissionError("日志任务或游标不符")
        self.checksum.update(self.pending[:self.sent])
        if sha != self.checksum.digest():
            raise ValueError("本机日志摘要不符")
        self.acked = offset
        del self.pending[:self.sent]
        self.sent = min(FRAME,len(self.pending))
        return b"F" if eof and not self.pending else b"D"+self.pending[:self.sent]

    def relay(self, listener, reader):
        eof = False
        last = time.monotonic()
        try:
            while not self.abort.is_set():
                if time.monotonic()-last > 60:
                    raise TimeoutError("本机日志接收端超时")
                ready = select.select([listener] if eof else [listener, reader], [], [], .25)[0]
                if reader in ready:
                    block = os.read(reader,65536)
                    eof = not block
                    self.push(block)
                if listener not in ready:
                    continue
                with listener.accept()[0] as peer:
                    peer.settimeout(3)
                    _,uid,_ = struct.unpack("3i",peer.getsockopt(socket.SOL_SOCKET,socket.SO_PEERCRED,12))
                    if uid != os.getuid():
                        raise PermissionError("日志接收身份不符")
                    with peer.makefile("rb") as stream:
                        key,offset,sha = struct.unpack("!32sQ32s",stream.read(72))
                    reply = self.acknowledge(key,offset,sha,eof)
                    peer.sendall(reply)
                    last = time.monotonic()
                    if reply==b"F":
                        return
        finally:
            fault = sys.exception()
            if fault:
                self.failure = type(fault).__name__
                if not self.finishing.is_set():
                    os.kill(os.getpid(), signal.SIGTERM)
                # 失败后的清退同样不能让写端堵在已停止读取的管道上。
                while not self.abort.is_set():
                    if select.select([reader],[],[],.25)[0] and not os.read(reader,65536):
                        break

    def capture(self, plan, root, deadline, completed):
        with socket.socket(socket.AF_UNIX) as server, ThreadPoolExecutor(1) as executor:
            server.bind(str(self.directory/"pull.sock"))
            server.listen(1)
            reader, writer = os.pipe()
            with os.fdopen(reader,"rb",buffering=0) as source, open(os.devnull,"wb") as sink:
                os.dup2(writer,1)
                os.dup2(writer,2)
                os.close(writer)
                relay = executor.submit(self.relay,server,source.fileno())
                try:
                    os.environ["CHD_Q3_LOCAL_LOG"] = "1"
                    run_stages(plan,root,deadline,completed)
                finally:
                    self.finishing.set()
                    fault = sys.exception()
                    try:
                        if fault and not relay.done():
                            traceback.print_exception(fault)
                        sys.stdout.flush()
                        sys.stderr.flush()
                    finally:
                        os.dup2(sink.fileno(),1)
                        os.dup2(sink.fileno(),2)
                        wait([relay],timeout=max(0,min(15,deadline+15-time.monotonic())))
                        if not relay.done():
                            self.failure = self.failure or "DrainTimeout"
                            self.abort.set()
                            wait([relay])
                            if not fault:
                                raise TimeoutError("本机日志未在时限内确认")
                        elif relay.exception() is not None and not fault:
                            relay.result()


def device_count(stage):
    if stage not in STAGES:
        raise ValueError("未知检查阶段")
    return 1 if stage == "predict" else 2 if stage in GPU_STAGES else 0


def request_for(api, defaults, plan, stage, remaining):
    # 用真实 CHT 类型限定最大资源与拓扑，仅作约束，准入由宿主工厂执行一次。
    if stage not in requested_stages(plan) or remaining <= 0:
        raise ValueError("阶段或剩余时限无效")
    gpu = stage in GPU_STAGES
    world = max(1,device_count(stage))
    slots = plan["cpus"]
    amount = lease_bytes(plan)
    batches = [2, 2] if stage in ("localizer", "local", "resume") else [1]*world
    resources = dict(defaults, device="cuda" if gpu else "cpu", cpu_threads=slots,
                     memory_policy="shared_host_95", ram_fraction=.95, memory_burst=False,
                     memory_margin_fraction=0., memory_limit_bytes=amount, precision="fp32",
                     gpu_count=device_count(stage), min_gpus=world if gpu else None, gpu_ids=None,
                     share=False, batch_layout=batches, host_max_wait=remaining,
                     max_wait=remaining, wait_seconds=remaining, release_and_regroup=False,
                     gpu_spec=dict(resource_model=PROTOCOL, stage=stage))
    demand = api.ResourceDemand(fixed_bytes=amount, cpu_slots=slots,
                                gpu_count=device_count(stage), local_batches=batches)
    return api.RuntimeRequest(plan["job"], stage, Path(plan["registry"]),
                              Path(plan["root"])/"admission"/stage, resources, demand)


def lease_bytes(plan):
    # 组硬上限包括未计入进程 PSS 的文件页和系统开销。
    return plan["memory_bytes"] * 9 // 10


def gpu_node(raw, key):
    root = ElementTree.fromstring(raw)
    cards = root.findall("gpu")
    if len(cards) != 1 or cards[0].findtext("uuid") != key:
        raise ValueError("显卡身份不匹配")
    minor = cards[0].findtext("minor_number")
    if not minor or not minor.isdecimal():
        raise ValueError("无法核对显卡设备号")
    return "/dev/nvidia" + minor


def device_files(cards):
    devices = ["/dev/nvidiactl", "/dev/nvidia-uvm"]
    for card in cards:
        if not re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", card["uuid"]):
            raise ValueError("显卡 UUID 无效")
        raw = subprocess.check_output(["/usr/bin/nvidia-smi", "-q", "-x", "-i", card["uuid"]], timeout=8)
        devices.append(gpu_node(raw, card["uuid"]))
    if len(set(devices)) != len(cards)+2 or not all(Path(p).is_char_device() for p in devices):
        raise RuntimeError("需要不同的已授权物理显卡及 NVIDIA 控制、UVM 设备")
    return devices


def child_command(plan, stage, cards, cpus, devices, storage, *, inspect_only=False):
    if stage not in requested_stages(plan) or len(cards) != device_count(stage):
        raise ValueError("阶段和实际获准的显卡数量不一致")
    if not max(1,len(cards)) <= len(cpus) <= plan["cpus"] or len(set(cpus)) != len(cpus):
        raise ValueError("CPU 亲和性不足")
    if len(devices) != (len(cards)+2 if cards else 0) or (cards and (
            devices[:2] != ["/dev/nvidiactl","/dev/nvidia-uvm"] or
            not all(re.fullmatch("/dev/nvidia[0-9]+",p) for p in devices[2:]))):
        raise ValueError("设备绑定与实际分配不一致")
    root = Path(plan["root"])
    work = root / "work"
    cmd = ["/usr/bin/taskset", "--cpu-list", ",".join(map(str, cpus)),
           "/usr/bin/bwrap", "--unshare-all", "--die-with-parent", "--new-session",
           "--clearenv", "--cap-drop", "ALL", "--dev", "/dev", "--tmpfs", "/dev/shm",
           "--proc", "/proc", "--tmpfs", "/run"]
    for path in ("/usr", "/lib", "/lib64", "/bin", "/etc/ld.so.cache", "/sys"):
        cmd.extend(["--ro-bind-try", path, path])
    cmd.extend(["--ro-bind", str(BASE), str(BASE), "--ro-bind", str(root), str(root),
                "--ro-bind", str(storage), str(storage),
                "--ro-bind", plan["registry"], plan["registry"], "--tmpfs",str(root/"stream"),
                "--chdir", str(work)])
    if inspect_only:
        if stage!="prepare" or cards:
            raise ValueError("检查只能在CPU准备之前执行")
        cmd.extend(["--tmpfs", str(root/"ipc")])
        operation = ["q3-inspect"]
    else:
        channel = str(root/"ipc"/stage)
        cmd.extend(["--ro-bind", channel, channel,
                    "--bind", str(work), str(work)])
        operation = ["q3-check","--stage",stage]
    for path in devices:
        cmd.extend(["--dev-bind", path, path])
    env = dict(HOME=str(work), TMPDIR="/run", CHD_RUNTIME_DIR=str(work), CHD_Q3_LOCAL_LOG="1",
               PATH=f"{ENV}:/usr/bin:/bin", LANG="C.UTF-8", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NCCL_SOCKET_IFNAME="=lo",
               GLOO_SOCKET_IFNAME="lo", NCCL_IB_DISABLE="1", NCCL_DEBUG="WARN",
               CUDA_VISIBLE_DEVICES=",".join(card["uuid"] for card in cards))
    for key, value in env.items():
        cmd.extend(["--setenv", key, value])
    return [*cmd, "--", str(ENV/"python"), "-u", "-E", "-s", "-B",
            str(Path(plan["code"])/"run.py"), "models", *operation,
            "--config", str(root/"plan.json"),
            "--prepared", str(COURSE/"configs/ImageCHD-Q-R2_fold0/prepared.json")]


def terminate(signum, frame):
    raise SystemExit(128+signum)


def idle(row, plan):
    return (row["uuid"] in plan["allowed"] and not row["busy"] and row["utilization"] == 0
            and row["free"] >= max(plan["min_free_mib"]*2**20, row["total"]*.95))


def wait_visible(plan, stage, deadline, resources):
    from chd_segmentation.acceleration.registry import inventory
    count = device_count(stage)
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(plan["allowed"]) if count else ""
    if not count:
        return
    previous = set()
    while time.monotonic() < deadline:
        rows = inventory(resources=resources)
        if len(rows) < count:
            raise PermissionError("实际可见设备数量不足")
        candidates = {row["uuid"] for row in rows if idle(row,plan)}
        stable = previous & candidates
        if len(stable) >= count:
            os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(sorted(stable))
            return
        print(json.dumps(dict(stage=stage, waiting="idle_gpus", required=count,
                              free=len(candidates), stable=len(stable))),flush=True)
        previous = candidates
        time.sleep(min(5.,max(0.,deadline-time.monotonic())))
    raise TimeoutError("等待稳定空闲显卡超时")


def supervise(api, bridge, plan, stage, deadline, policy, storage):
    session = bridge.session
    channel = Path(plan["root"])/"ipc"/stage
    if Path(bridge.socket_dir) != channel or channel.resolve(strict=True) != channel:
        raise ValueError("宿主通道目录不符")
    if (Path(session.request.registry_root) != policy.registry_root
            or session.request.resources["memory_policy"] != "shared_host_95"
            or session.request.resources["share"]
            or session.request.resources["memory_burst"]
            or session.request.resources["memory_limit_bytes"] > lease_bytes(plan)
            or (stage in GPU_STAGES and session.shares != policy.demand.local_batches)):
        raise RuntimeError("实际登记目录、策略或份额与批准条件不同")
    import psutil
    from chd_segmentation.acceleration.registry import inventory
    cards = session.allocation.gpus
    if len(cards) != device_count(stage):
        raise RuntimeError("资源分配未返回请求的完整设备")
    if len({c["uuid"] for c in cards}) != len(cards) or session.world != max(1,device_count(stage)):
        raise RuntimeError("设备重复或进程数不符合计划")
    if not 0 < session.capacity <= lease_bytes(plan) or not 0 < session.cpu_slots <= plan["cpus"]:
        raise MemoryError("本阶段资源超出批准范围")
    client = api.ResourceClient(session.handle)
    while True:
        state = client.snapshot()
        if state.cancelled or state.sample_age_seconds > 15 or time.monotonic() >= deadline:
            raise RuntimeError("开始阶段前资源会话已取消、过期或到达时限")
        if not state.paused:
            break
        bridge.check()
        time.sleep(.5)
    command = child_command(plan, stage, cards, sorted(os.sched_getaffinity(0))[:session.cpu_slots],
                            device_files(cards) if cards else [], storage)
    if cards:
        observed = {row["uuid"]:row for row in inventory(resources=session.request.resources)}
        if any(not idle(observed[card["uuid"]], plan) for card in cards):
            raise RuntimeError("已登记显卡不再空闲或超出授权范围，停止启动")
    bridge.check()
    if time.monotonic() >= deadline:
        raise TimeoutError("启动前达到本次实验总时限")
    print(json.dumps(dict(stage=stage, owner=session.owner, capacity=session.capacity,
                          uuids=[g["uuid"] for g in cards], started=time.time())), flush=True)
    with subprocess.Popen(command, stdin=subprocess.DEVNULL) as child:
        try:
            worker = psutil.Process(child.pid)
            bridge.bind_launcher(worker.pid, worker.create_time())
            while child.poll() is None:
                if time.monotonic() >= deadline:
                    raise TimeoutError("本次实验总时限已到")
                sample = client.snapshot()
                if sample.cancelled or sample.sample_age_seconds > 15:
                    raise MemoryError("资源会话已取消或监控过期")
                if session.capacity > lease_bytes(plan) or session.cpu_slots > plan["cpus"]:
                    raise MemoryError("本次重规划超出批准资源")
                # 运行期压力由共用同一会话的 AGuard 在安全边界暂停。
                bridge.check()
                time.sleep(.5)
        finally:
            if child.poll() is None:
                child.kill()
            code = child.wait()
            print(json.dumps(dict(stage=stage, exit_code=code, ended=time.time())), flush=True)
        if code:
            raise subprocess.CalledProcessError(code, command)
        bridge.check()


def remaining(deadline):
    left = deadline-time.monotonic()
    if left <= 0:
        raise TimeoutError("本次检查累计时限已到")
    return left


def inspect_budget(plan,root,storage,deadline):
    cpus = sorted(os.sched_getaffinity(0))[:plan["cpus"]]
    cmd = child_command(plan,"prepare",[],cpus,[],storage,inspect_only=True)
    raw = subprocess.check_output(cmd,stdin=subprocess.DEVNULL,timeout=remaining(deadline))
    data = json.loads(raw)
    budget = data["budget"]
    prepare_only = requested_stages(plan) == ("prepare",)
    estimate = budget["work_disk_estimate_bytes"]
    disk = os.statvfs(root)
    if prepare_only and (data["q3_check"]["operation"]!="prepare" or data["scope"]!="q3_cpu_preparation"
            or data["weights_loaded"]!=0 or data["training_complete"] is not False
            or any(budget[k]!=0 for k in ("training_gpu_count","prediction_gpu_count","attempts_total",
                                           "checkpoint_commits","model_forwards","model_initializations"))):
        raise RuntimeError("准备预检未明确零显卡")
    if (data["job"]!=plan["job"] or data["protocol"]!=PROTOCOL or data["independent_effect"] is not False
            or data["source"]["sha"]!=plan["runner_sha"]
            or data["storage"]["root"]!=str(storage) or budget["global_updates"]!=(0 if prepare_only else 3)
            or budget["training_shares"]!=([] if prepare_only else [2,2])
            or not 0<budget["work_files_estimate_max"]<=(256 if prepare_only else 2048)
            or not 0<estimate<=(1 if prepare_only else 32)*2**30 or disk.f_bavail*disk.f_frsize<estimate+2**30):
        raise RuntimeError("两例预检身份、训练计划或可用磁盘预算不符合要求")
    print(json.dumps(dict(event="q3_inspected",budget=budget,source=data["source"])),flush=True)


def validate_receipt(root,plan,stage):
    if stage not in requested_stages(plan):
        raise ValueError("凭据阶段超出计划")
    if stage in STAGES:
        receipt = root/"work"/"receipts"/(stage+".json")
        if receipt.resolve(strict=True)!=receipt:
            raise PermissionError("阶段凭据路径无效")
        row = json.loads(receipt.read_bytes())
        if (row["protocol"]!=PROTOCOL or row["job"]!=plan["job"] or row["stage"]!=stage
                or row["complete"] is not True or row["independent_effect"] is not False):
            raise RuntimeError("实际阶段凭据不符")
        if plan.get("operation")=="prepare" and (row["operation"]!="prepare" or row["device"]!="cpu"
                or row["training_complete"] is not False or row["scope"]!="q3_cpu_preparation"
                or any(row[k]!=0 for k in ("models_loaded","gpus_requested","optimizer_updates",
                                            "model_forwards","checkpoint_commits"))
                or [item["selected_case_ids"] for item in row["prepared_stages"]]!=[[plan["case_a"]],[plan["case_b"]]]):
            raise RuntimeError("准备凭据未覆盖获准的两例 CPU 流程")


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("plan", type=Path)
    parser.add_argument("digest")
    args = parser.parse_args()
    path = args.plan
    plan = json.loads(path.read_bytes())
    root = COURSE / plan["job"]
    original = (root/"authorization.json").read_bytes()
    authorization = json.loads(original)
    stages = requested_stages(plan)
    vox = stages == (VOX_STAGE,)
    lock = None if vox else Path(authorization.pop("volume_lock"))
    if (hashlib.sha256(original).hexdigest() != args.digest or
            authorization != {k:v for k,v in plan.items() if k not in ("root","allowed")}):
        raise PermissionError("计划内容与本机授权不一致")
    if (not re.fullmatch(r"voxtell-eval-[a-f0-9]{8}" if vox else r"q3-[a-f0-9]{32}", plan["job"])
            or path != root/"plan.json" or not re.fullmatch("[0-9a-f]{40}", plan["runner_sha"])
            or str(root) != plan["root"] or path.resolve(strict=True) != path
            or plan["registry"] != str(COURSE/"resources") or not 30 <= plan["seconds"] <= 7200):
        raise ValueError("实验标识与目录不一致")
    signal.signal(signal.SIGTERM, terminate)
    deadline = time.monotonic() + plan["seconds"]
    code = Path(plan["code"])
    if (code.parent.parent != COURSE/("q3-pin-"+plan["runner_sha"])/"code-snapshots"
            or not re.fullmatch(plan["runner_sha"]+"-[a-f0-9]{16}",code.parent.name)
            or Path(__file__).resolve().parents[1] != BASE/"code-releases"/("controller-"+plan["runner_sha"])
            or code.resolve(strict=True)!=code or code.name!="code" or not (code/".snapshot.json").is_file()):
        raise ValueError("必须使用已核验的独立代码快照")
    completed = []
    logs = LogStream(root,args.digest)
    try:
        if not vox:
            verify_volume(root, lock)
        logs.capture(plan,root,deadline-18,completed)
    finally:
        failure = sys.exception()
        status = failure.code if isinstance(failure,SystemExit) else int(failure is not None)
        record = dict(job=plan["job"], digest=args.digest, stages=completed,
                      training_complete=stages==STAGES and completed==list(STAGES) and failure is None and not logs.failure,
                      operation=plan.get("operation","six-stage"), requested_stages=stages,
                      controller_exit_code=status,
                      log_bytes=logs.received, log_acked=logs.acked, log_error=logs.failure,
                      log_sha256=logs.checksum.hexdigest(),
                      complete=completed == list(stages) and failure is None and not logs.failure,
                      error=type(failure).__name__ if failure else None, ended=time.time())
        with (root/"exit.json").open("x", encoding="utf-8") as stream:
            json.dump(record,stream)
        print(json.dumps(record), flush=True)


def verify_volume(root, lock):
    expected = Path(os.environ["CHD_Q3_VOLUME_LOCK_ROOT"])/f"q3-evaluation-{root.stat().st_dev}.lock"
    home_lock = Path("/home") / BASE.name / ".local/state/chd-segmentation/locks/q3-evaluation-2128.lock"
    if (lock != expected or ".." in lock.parts or not (lock.is_relative_to(BASE) or lock == home_lock)
            or lock.resolve(strict=True) != lock):
        raise PermissionError("卷锁身份与本批工作卷不符")
    info = lock.lstat()
    if lock == home_lock and (os.environ.get("SANDBOX_LOCK_ID") != f"{info.st_dev}:{info.st_ino}"
            or stat.S_IMODE(info.st_mode) != 0o600):
        raise PermissionError("挂载的卷锁与预检对象不一致")
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size
            or info.st_uid != os.getuid() or info.st_mode & 0o077):
        raise PermissionError("原卷锁文件的类型、权限或内容不符")


def verify_storage_mounts():
    storage = Path(os.environ["SANDBOX_STORAGE_ROOT"])
    prepared = json.loads((COURSE/"configs/ImageCHD-Q-R2_fold0/prepared.json").read_bytes())
    if (storage != Path(prepared["storage"]["root"]) or storage.resolve(strict=True) != storage
            or BASE/"data/chd-segmentation/preprocessed" not in storage.parents):
        raise PermissionError("预处理登记目录与原准备清单不符")
    parent = storage.lstat()
    if (not stat.S_ISDIR(parent.st_mode) or parent.st_uid != os.getuid()
            or parent.st_gid != os.getgid() or stat.S_IMODE(parent.st_mode) != 0o775
            or f"{parent.st_dev}:{parent.st_ino}" != os.environ["SANDBOX_STORAGE_ID"]):
        raise PermissionError("原登记父目录身份或权限变化")
    permitted = {".run.lock", "references.json"}
    for name in permitted:
        info = (storage/name).lstat()
        # 引用表由正式写入器原子替换，锁文件则必须始终为同一对象。
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.getuid()
                or info.st_gid != os.getgid() or stat.S_IMODE(info.st_mode) not in (0o600,0o640,0o644,0o664)
                or (name == ".run.lock" and (info.st_size or
                    f"{info.st_dev}:{info.st_ino}" != os.environ["SANDBOX_RUN_LOCK_ID"]))):
            raise PermissionError("引用登记或锁的身份不符")
    entries = []
    for child in sorted(storage.iterdir()):
        if child.name in permitted:
            continue
        info = child.lstat()
        kind = "d" if stat.S_ISDIR(info.st_mode) else "f" if stat.S_ISREG(info.st_mode) else None
        if (not kind or child.name == "references.json.pending"
                or not os.statvfs(child).f_flag & os.ST_RDONLY):
            raise PermissionError("原预处理条目未受只读保护或存在未完成登记")
        entries.append(f"{kind}:{info.st_dev}:{info.st_ino}:{info.st_nlink}:{child.name}")
    if hashlib.sha256("\0".join(entries).encode()).hexdigest()!=os.environ["SANDBOX_STORAGE_SEAL"]:
        raise PermissionError("预处理目录的已保护文件清单或身份改变")
    return storage


def verify_group(plan):
    from chd_segmentation.acceleration.host import host_capacity
    leaf = host_capacity()["cgroups"][0]
    if (leaf["limit_bytes"] != plan["memory_bytes"] or leaf["cpu_quota"] != plan["cpus"]
            or (Path(leaf["path"])/"memory.swap.max").read_text().strip() != "0"):
        raise RuntimeError("本服务 cgroup 的内存、CPU 或 swap 限额与计划不符")


def vox_sources(plan):
    for path, field in ((VOX_CONFIG,"config_sha256"),(VOX_PREDICTIONS/"summary.json","summary_sha256")):
        if path.resolve(strict=True)!=path or not path.is_file() or not 0<path.stat().st_size<=1024**2:
            raise PermissionError("冻结来源路径或大小不符")
        content = path.read_text(encoding="utf-8").rstrip("\n")
        if hashlib.sha256(content.encode()).hexdigest()!=plan[field]:
            raise ValueError("冻结来源摘要变化 "+field)
    summary = json.loads(content)
    if len(summary["cases"])!=33 or len({row["case_id"] for row in summary["cases"]})!=33:
        raise ValueError("需要完整且无重复的33例预测")
    return summary


def vox_command(plan, root, cpus):
    if requested_stages(plan)!=(VOX_STAGE,) or len(set(cpus))!=2 or len(cpus)!=2:
        raise ValueError("需要独立双 CPU 评价计划")
    metrics = str(root/"metrics")
    # 保留宿主 PID 和 cgroup 视图，只有评价进程向原共享账本申请一次。
    args = ["/usr/bin/taskset","--cpu-list",",".join(map(str,cpus)),
            "/usr/bin/bwrap","--unshare-user","--unshare-net","--unshare-ipc","--unshare-uts",
            "--new-session","--die-with-parent","--clearenv","--cap-drop","ALL",
            "--dev","/dev","--tmpfs","/dev/shm","--tmpfs","/run","--ro-bind","/proc","/proc"]
    for path in ("/usr","/lib","/lib64","/bin","/etc/ld.so.cache","/sys"):
        args.extend(["--ro-bind-try",path,path])
    args.extend(["--ro-bind",str(BASE),str(BASE),"--tmpfs",str(root/"stream"),
                 "--bind",plan["registry"],plan["registry"],"--bind",metrics,metrics,"--chdir",metrics])
    env = dict(HOME="/run",TMPDIR="/run",CHD_RUNTIME_DIR=metrics,CHD_Q3_LOCAL_LOG="1",
               PATH=f"{ENV}:/usr/bin:/bin",LANG="C.UTF-8",OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",CUDA_VISIBLE_DEVICES="")
    for key,value in env.items():
        args.extend(["--setenv",key,value])
    return [*args,"--",str(ENV/"python"),"-u","-E","-s","-B",str(Path(plan["code"])/"run.py"),
            "models","voxtell","evaluate","--config",str(VOX_CONFIG),
            "--prediction-dir",str(VOX_PREDICTIONS),"--output",metrics+"/test-dice.json",
            "--role","test","--cpu-threads","2","--ram-bytes",str(plan["memory_bytes"])]


def evaluate_vox(plan, root, deadline):
    source = vox_sources(plan)
    disk = os.statvfs(root)
    if disk.f_bavail*disk.f_frsize<64*1024**2:
        raise OSError("独立评价目录空间不足")
    metrics = root/"metrics"
    metrics.mkdir(mode=0o700)
    command = vox_command(plan,root,sorted(os.sched_getaffinity(0))[:2])
    with subprocess.Popen(command,stdin=subprocess.DEVNULL) as child:
        try:
            status = child.wait(timeout=remaining(deadline))
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
    if status:
        raise subprocess.CalledProcessError(status,command)
    output = metrics/"test-dice.json"
    if output.resolve(strict=True)!=output or not output.is_file() or output.stat().st_size>8*1024**2:
        raise PermissionError("评价结果路径或大小不符")
    result = json.loads(output.read_bytes())
    run = result["evaluation_execution"]
    if (vox_sources(plan)!=source or result["scope"]!="frozen_full_test"
            or set(result["aggregate"])!={str(index) for index in range(1,8)}
            or result["technical"] is not False or result["reused"] is not False
            or result["metric"]!="independent-binary-known-dice-v1"
            or result["input_extent"]!="source_full_volume"
            or result["cohort_scope"]!="formal_frozen_cohort"
            or result["source_role"]!="test" or result["role_selection"]!="full"
            or sorted(c["case_id"] for c in result["cases"])!=sorted(c["case_id"] for c in source["cases"])
            or run["device"]!="cpu" or run["gpu_count"]!=0 or run["model_loaded"] is not False
            or run["metric_computation_executed"] is not True or run["requested_cpu_threads"]!=2
            or not 1<=run["workers"]<=run["applied_cpu_slots"]<=2
            or run["planned_ram_limit_bytes"]!=plan["memory_bytes"]
            or run["case_workspace_bytes"]!=max(prod(c["prediction"]["input_shape"]) for c in source["cases"])*40
            or not 256*2**20+run["workers"]*run["case_workspace_bytes"]<=run["admitted_bytes"]<=plan["memory_bytes"]):
        raise RuntimeError("完整冻结测试集评价凭据不符合计划")


def run_stages(plan, root, deadline, completed):
    for directory, key in ((root, "SANDBOX_JOB_ID"), (Path(__file__).resolve().parents[1], "SANDBOX_RUNNER_ID")):
        info = directory.lstat()
        if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid()
                or stat.S_IMODE(info.st_mode) != 0o700
                or f"{info.st_dev}:{info.st_ino}" != os.environ[key]):
            raise PermissionError("独立任务或控制器目录身份变化")
    stages = requested_stages(plan)
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(plan["allowed"])
    sys.path.insert(0,str(Path(plan["code"])/"src"))
    verify_group(plan)
    if stages == (VOX_STAGE,):
        evaluate_vox(plan,root,deadline)
        completed.append(VOX_STAGE)
        return
    storage = verify_storage_mounts()
    for name in ("work","ipc","admission"):
        (root/name).mkdir(mode=0o700)
    inspect_budget(plan,root,storage,deadline)
    from chd_segmentation import acceleration as api
    from chd_segmentation.config import DEFAULTS
    from chd_segmentation.models.q3.check import host_lease
    if len(os.fsencode(root/"ipc"/"localizer"/"lease.sock")) > 107:
        raise ValueError("实验目录过长，无法建立独立进程通道")
    for stage in stages:
        if stage in GPU_STAGES:
            wait_visible(plan,stage,deadline,DEFAULTS["resources"])
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
        remaining = deadline-time.monotonic()
        policy = request_for(api, DEFAULTS["resources"], plan, stage, remaining)
        if verify_storage_mounts() != storage:
            raise PermissionError("预处理登记根在运行中改变")
        with host_lease(plan, stage, remaining) as bridge:
            supervise(api, bridge, plan, stage, deadline, policy, storage)
        validate_receipt(root,plan,stage)
        completed.append(stage)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--pull"]:
        pull_log("/stream/pull.sock",sys.argv[2],int(sys.argv[3]),sys.argv[4])
    else:
        main()
