# 2026-11-29 | GPT-6 / 先心agent项目助手1 | JSON、YAML、TOML配置读写
import json
from pathlib import Path


def loads_config(text: str, suffix: str) -> dict:
    suffix = suffix.lower()
    if suffix == ".json":
        value = json.loads(text)
    elif suffix in {".yaml", ".yml"}:
        import yaml

        value = yaml.safe_load(text)
    elif suffix == ".toml":
        import tomllib

        value = tomllib.loads(text)
    else:
        raise ValueError("配置扩展名必须为.json、.yaml、.yml或.toml")
    if not isinstance(value, dict):
        raise ValueError("配置顶层必须为对象")
    return value


def dumps_config(value: dict, suffix: str) -> str:
    suffix = suffix.lower()
    if suffix == ".json":
        return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if suffix in {".yaml", ".yml"}:
        import yaml

        return yaml.safe_dump(value, allow_unicode=True, sort_keys=False)
    if suffix == ".toml":
        import tomlkit

        return tomlkit.dumps(value)
    raise ValueError("配置扩展名必须为.json、.yaml、.yml或.toml")


def load_config_file(path: str | Path) -> dict:
    source = Path(path).resolve(strict=True)
    return loads_config(source.read_text(encoding="utf-8-sig"), source.suffix)
