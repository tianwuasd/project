# 2026-11-30｜GPT-6｜代码助手2｜有界运行清单避开尚未提交的原子快照目录。
import argparse
import json
import os
from pathlib import Path
import stat
import sys
from time import perf_counter


def inventory(root,skip_snapshot_pending=False):
    if os.name!='nt':
        raise OSError('此清单使用Windows目录枚举缓存的元数据')
    root = Path(root).absolute()
    if root.resolve(strict=True)!=root or root.is_symlink() or not root.is_dir():
        raise ValueError('清单根目录须为已有的真实目录')
    rows, pending = [],[root]
    while pending:
        directory = pending.pop()
        with os.scandir(directory) as entries:
            for entry in entries:
                # Windows的DirEntry元数据来自本次目录枚举，后续不按路径再次stat。
                record = entry.stat(follow_symlinks=False)
                path = Path(entry.path)
                if not path.is_relative_to(root) or record.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                    raise ValueError('清单包含目录外路径或重解析点：'+str(path))
                if stat.S_ISDIR(record.st_mode):
                    # 快照提交会重命名此目录；运行期不持其目录句柄，结束后的完整清单仍核对全部内容。
                    if skip_snapshot_pending and directory.name=='code-snapshots' and path.name.startswith('.pending-'):
                        continue
                    pending.append(path)
                elif stat.S_ISREG(record.st_mode):
                    rows.append(dict(path=str(path),bytes=record.st_size,mtime_ns=record.st_mtime_ns))
                else:
                    raise ValueError('清单包含非常规文件：'+str(path))
    return rows


def no_writes(event,args):
    if event=='open' and args[2] & (os.O_CREAT|os.O_TRUNC|os.O_WRONLY|os.O_RDWR|os.O_APPEND):
        raise PermissionError('元数据检查禁止写入')
    if event in {'os.mkdir','os.rename','os.remove','os.rmdir','os.link','os.symlink','os.truncate',
                 'os.chmod','socket.connect','subprocess.Popen'}:
        raise PermissionError('元数据检查禁止副作用：'+event)


def main():
    if not sys.dont_write_bytecode:
        raise ValueError('请使用python -B执行')
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,action='append',required=True)
    args = parser.parse_args()
    if not 1<=len(args.root)<=2:
        parser.error('仅检查1–2个真实目录')
    sys.addaudithook(no_writes)
    began = perf_counter()
    results = []
    for root in args.root:
        started = perf_counter()
        rows = inventory(root)
        results.append(dict(root=str(root),files=len(rows),bytes=sum(row['bytes'] for row in rows),
            seconds=perf_counter()-started))
    print(json.dumps(dict(results=results,seconds=perf_counter()-began,updates=0,output_files=0,
        scope='真实目录的Windows枚举元数据；未注入文件删除或模型任务'),ensure_ascii=False))


if __name__=='__main__':
    main()
