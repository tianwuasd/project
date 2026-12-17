import argparse
from datetime import datetime
import hashlib
import io
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile


# 2026-12-17｜STUNet本机工程代码助手：只导出固定公开对象，不读取维护树未提交内容。
REVISION = '3272e09eef4c28e2505584fffceb090cc63e2122'
TREE = '2dc61816c65602a22fe2c432a97a38a12ccf6958'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repository', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    tree = subprocess.check_output(['git', '--no-lazy-fetch', '-C', str(args.repository), 'rev-parse',
                                    REVISION + ':chd-segmentation/src'], text=True).strip()
    if tree != TREE:
        raise ValueError('固定公开源码树不一致')
    if args.output.exists():
        raise FileExistsError('vendor输出必须是新目录')
    payload = subprocess.check_output(['git', '--no-lazy-fetch', '-C', str(args.repository), 'archive', '--format=zip',
                                       REVISION + ':chd-segmentation/src'])
    with ZipFile(io.BytesIO(payload)) as archive:
        names = [name for name in archive.namelist() if not name.endswith('/')]
        if not names or any(not name.startswith('chd_segmentation/') or '..' in Path(name).parts for name in names):
            raise ValueError('源码归档路径不符合合同')
        members = {name: hashlib.sha256(archive.read(name)).hexdigest() for name in names}
    record = dict(date=datetime.now().astimezone().isoformat(), operator='STUNet本机工程代码助手',
                  revision=REVISION, source_tree=TREE, file='cht-src.zip',
                  sha256=hashlib.sha256(payload).hexdigest(), bytes=len(payload), members=members)
    args.output.mkdir(parents=False)
    with (args.output / 'cht-src.zip').open('xb') as stream:
        stream.write(payload)
    with (args.output / 'source.json').open('x', encoding='utf-8') as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2)
    print(json.dumps({key: value for key, value in record.items() if key != 'members'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
