# 2026-11-29 | GPT-6 / 先心agent项目助手1 | 兼容overview/slice/contact/zoom入口
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chd_viewing_agent.cli import main

if __name__ == "__main__":
    main()
