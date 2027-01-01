#!/usr/bin/env python3
"""统一实验运行入口：配置校验、dry-run、环境采集、产物清单与记录草稿。

只用 Python 标准库。用法（仓库根目录）：

    python3 scripts/run_experiment.py init --output configs/my-exp.json --name my-exp
    python3 scripts/run_experiment.py validate --config configs/my-exp.json
    python3 scripts/run_experiment.py dry-run  --config configs/my-exp.json
    python3 scripts/run_experiment.py run      --config configs/my-exp.json
    python3 scripts/run_experiment.py compare runs/a/manifest.json runs/b/manifest.json

设计边界（与 docs/实验记录规范与复现流程.md 一致）：
- 命令以 argv 数组执行，不经 shell；配置里不写管道/重定向，需要时写成脚本再调用。
- 不编造信息：上游 commit、依赖版本、产物哈希只记录实测值；采不到就记 null
  并在记录草稿里标「待补」，不拿猜测填充。
- 生成的 record.md 是草稿（experiment-record-draft 标记）：结果数字与结论
  必须人工填写、删净占位后，才能改成严格记录标记并移入 docs/。
- 本工具只保证「这次运行被如实记录」，不声称复现了任何未实际运行的实验；
  compare 只对照两次运行清单的关键字段，三档判定（逐字节/基本复现/不复现）
  仍按规范由人结合结果数字作出。
"""

import argparse
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
from datetime import datetime
from importlib import metadata
from pathlib import Path

SCHEMA_VERSION = 1
PLACEHOLDER_RE = re.compile(r"<[^>\n]{1,60}>|TODO|待填写|XXX")
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
COMMIT_RE = re.compile(r"^[0-9a-f]{7,40}$")
# {word} 形式一律按替换 token 看待（文档口径）：含数字/大写/连字符的
# 变体（{seed1}、{Seed}、{output-dir}）多半是已知 token 的笔误，旧
# 正则只认 [a-z_] 会让它们逃过未知 token 校验、原样传给命令静默出错。
TOKEN_RE = re.compile(r"\{([A-Za-z0-9_-]+)\}")
KNOWN_TOKENS = {"seed", "output_dir", "config_dir", "run_name"}

REQUIRED_KEYS = {
    "schema_version", "name", "purpose", "command", "seed",
    "inputs", "outputs", "packages", "upstream", "data", "hyperparameters",
}
OPTIONAL_KEYS = {
    "description", "notes", "cwd", "seed_note", "env_record",
    "timeout_seconds", "upstream_dir",
}


# ---------------------------------------------------------------- 配置校验

def _placeholder_hits(value, where: str, problems: list[str]) -> None:
    if isinstance(value, str):
        hit = PLACEHOLDER_RE.search(value)
        if hit:
            problems.append(f"{where}：仍有占位符 {hit.group(0)!r}，填实后再运行")
    elif isinstance(value, list):
        for i, item in enumerate(value):
            _placeholder_hits(item, f"{where}[{i}]", problems)
    elif isinstance(value, dict):
        for key, item in value.items():
            # 键名也要查：init 模板的 hyperparameters 占位就在键名
            # （"<参数名>"），只填实值、漏改键名不得放行。
            if isinstance(key, str):
                hit = PLACEHOLDER_RE.search(key)
                if hit:
                    problems.append(
                        f"{where}：键名仍有占位符 {hit.group(0)!r}，填实后再运行")
            _placeholder_hits(item, f"{where}.{key}", problems)


def _non_finite_hits(value, where: str, problems: list[str]) -> None:
    """拦截 NaN/Infinity：Python json 默认接受这三个非标准常量，
    1e999 之类溢出字面量也解析为 inf。NaN 的 timeout 比较恒假会
    静默放行、Infinity 等于取消超时，超参数里的 NaN 还会让
    manifest 写出其他工具读不了的非法 JSON，故任意层级一律拦截。"""
    if isinstance(value, float) and not math.isfinite(value):
        problems.append(f"{where}：非有限数 {value!r} 不是合法 JSON 数值，"
                        "改有限数（无超时/未知用 null，不写 NaN/Infinity）")
    elif isinstance(value, list):
        for i, item in enumerate(value):
            _non_finite_hits(item, f"{where}[{i}]", problems)
    elif isinstance(value, dict):
        for key, item in value.items():
            _non_finite_hits(item, f"{where}.{key}", problems)


def _is_str_list(value) -> bool:
    return isinstance(value, list) and all(isinstance(v, str) and v for v in value)


def validate_config(data, label: str = "config", template: bool = False) -> list[str]:
    """校验实验配置，返回问题清单（空 = 通过）。

    template=True 时只查结构与类型，允许占位符（模板文件本身）；
    正式配置（configs/*.json）占位符一律拦截。
    """
    problems: list[str] = []
    if not isinstance(data, dict):
        return [f"{label}：顶层必须是 JSON 对象"]
    keys = set(data)
    for key in sorted(REQUIRED_KEYS - keys):
        problems.append(f"{label}：缺必填字段 {key!r}")
    for key in sorted(keys - REQUIRED_KEYS - OPTIONAL_KEYS):
        problems.append(f"{label}：未知字段 {key!r}（防拼写错误；新字段先改 schema 与文档）")
    if problems and not (REQUIRED_KEYS <= keys):
        return problems

    if data.get("schema_version") != SCHEMA_VERSION:
        problems.append(f"{label}：schema_version 必须是 {SCHEMA_VERSION}")
    name = data.get("name")
    if not isinstance(name, str) or not name:
        problems.append(f"{label}：name 必须是非空字符串")
    elif not template and not NAME_RE.match(name):
        problems.append(f"{label}：name {name!r} 须为小写 slug（字母/数字/-/_）")
    if not isinstance(data.get("purpose"), str) or not data["purpose"].strip():
        problems.append(f"{label}：purpose 必须是非空字符串（要回答的问题与假设）")
    if not _is_str_list(data.get("command")) or not data["command"]:
        problems.append(f"{label}：command 必须是非空 argv 字符串数组（不经 shell）")

    seed = data.get("seed")
    # 上限与 PYTHONHASHSEED 对齐：cmd_run 把 seed 原样写入该环境变量，
    # 超过 4294967295（2**32-1）时子进程 Python 在启动期 fatal 退出，
    # 配置却已通过校验、manifest 只记一次无谓的 failed，故在此拦截。
    if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool)
                              or seed < 0 or seed > 4294967295):
        problems.append(f"{label}：seed 须为 0-4294967295 的整数或 null"
                        "（上限为 PYTHONHASHSEED 可接受的最大值）")
    if seed is None and not (isinstance(data.get("seed_note"), str) and data["seed_note"].strip()):
        problems.append(f"{label}：seed 为 null 时必须写 seed_note（无随机性理由，或种子待补说明）")

    for field in ("inputs", "outputs", "packages"):
        if not _is_str_list(data.get(field)):
            problems.append(f"{label}：{field} 必须是字符串数组（可为空数组）")
    if "env_record" in data and not _is_str_list(data["env_record"]):
        problems.append(f"{label}：env_record 必须是字符串数组（要记录的环境变量名）")
    if "cwd" in data and not (isinstance(data["cwd"], str) and data["cwd"]):
        problems.append(f"{label}：cwd 必须是非空字符串（相对配置所在目录）")
    if "upstream_dir" in data and data["upstream_dir"] is not None \
            and not isinstance(data["upstream_dir"], str):
        problems.append(f"{label}：upstream_dir 须为字符串或 null（本地上游检出目录）")
    timeout = data.get("timeout_seconds")
    if timeout is not None and (not isinstance(timeout, (int, float))
                                 or isinstance(timeout, bool) or timeout <= 0):
        problems.append(f"{label}：timeout_seconds 须为正数或 null")
    if not isinstance(data.get("hyperparameters"), dict):
        problems.append(f"{label}：hyperparameters 必须是对象（与默认值不同的项逐项写清）")

    upstream = data.get("upstream")
    if not isinstance(upstream, dict):
        problems.append(f"{label}：upstream 必须是对象 {{repo, commit}}")
    else:
        for key in sorted(set(upstream) - {"repo", "commit"}):
            problems.append(f"{label}：upstream 未知字段 {key!r}")
        repo, commit = upstream.get("repo"), upstream.get("commit")
        if repo is not None and not (isinstance(repo, str) and repo):
            problems.append(f"{label}：upstream.repo 须为非空字符串或 null（未知标 null，不编造）")
        if commit is not None and not isinstance(commit, str):
            problems.append(f"{label}：upstream.commit 须为字符串或 null（未知标 null，不编造）")
        elif commit is not None and not template and not COMMIT_RE.match(commit):
            problems.append(f"{label}：upstream.commit {commit!r} 不是 7-40 位十六进制 SHA")

    data_field = data.get("data")
    if not isinstance(data_field, dict):
        problems.append(f"{label}：data 必须是对象 {{source, description}}")
    else:
        for key in sorted(set(data_field) - {"source", "description"}):
            problems.append(f"{label}：data 未知字段 {key!r}")
        if data_field.get("source") is not None and not isinstance(data_field.get("source"), str):
            problems.append(f"{label}：data.source 须为字符串或 null（未知标 null）")
        if not (isinstance(data_field.get("description"), str)
                and data_field["description"].strip()):
            problems.append(f"{label}：data.description 必须写清切片规则与规模（无数据写明理由）")

    # {token} 替换：未知 token、seed 为 null 却用 {seed} 都拦截。
    texts = []
    if _is_str_list(data.get("command")):
        texts += data["command"]
    for field in ("inputs", "outputs"):
        if _is_str_list(data.get(field)):
            texts += data[field]
    if isinstance(data.get("cwd"), str):
        texts.append(data["cwd"])
    for text in texts:
        for token in TOKEN_RE.findall(text):
            if token not in KNOWN_TOKENS:
                problems.append(
                    f"{label}：未知替换 token {{{token}}}（可用："
                    + ", ".join("{%s}" % t for t in sorted(KNOWN_TOKENS)) + "）")
            elif token == "seed" and seed is None:
                problems.append(f"{label}：seed 为 null，不能使用 {{seed}}")

    _non_finite_hits(data, label, problems)
    if not template:
        _placeholder_hits(data, label, problems)
    return problems


class DuplicateJsonKeyError(ValueError):
    """JSON 对象里同一键出现两次（任意层级）。"""


def loads_json_no_duplicate_keys(text: str):
    """解析 JSON 并拦截重复键：json 默认静默以后值覆盖前值，
    配置里写两遍 seed / 超参数时前一份意图无声消失、manifest 只记
    后值，复现时无从察觉；不同解析器对重复键取舍还不一致，故一律
    报错让作者删到只剩一份。check_records 的配置校验共用此口径。"""
    def _no_duplicates(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise DuplicateJsonKeyError(
                    f"JSON 重复键 {key!r}（同一对象里出现两次，"
                    "删到只剩一份，防后值静默覆盖前值）")
            obj[key] = value
        return obj
    return json.loads(text, object_pairs_hook=_no_duplicates)


def load_config(path: Path) -> tuple[dict | None, list[str]]:
    try:
        data = loads_json_no_duplicate_keys(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, [f"配置文件不存在：{path}"]
    except OSError as exc:
        # --config 指向目录（IsADirectoryError）、无读权限等同样是
        # 用户输入错误，报校验失败（退出码 2），不抛 traceback。
        return None, [f"配置文件无法读取：{path}（{exc}），"
                      "请确认它是一个可读的 JSON 文件"]
    except UnicodeDecodeError as exc:
        return None, [f"配置文件不是 UTF-8 编码：{path}（{exc}），"
                      "请转码为 UTF-8 后再运行"]
    except DuplicateJsonKeyError as exc:
        return None, [f"配置文件有重复键：{path}（{exc}）"]
    except json.JSONDecodeError as exc:
        return None, [f"配置文件不是合法 JSON：{path}（{exc}）"]
    return data, validate_config(data, label=str(path))


# ---------------------------------------------------------------- 环境与清单

def capture_environment(config: dict, config_dir: Path) -> dict:
    packages = {}
    for name in config.get("packages", []):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None  # 未安装如实记 null，不编造版本
    env_record = {key: os.environ.get(key) for key in config.get("env_record", [])}

    upstream_captured = {"commit": None, "dirty_files": None, "error": None}
    upstream_dir = config.get("upstream_dir")
    if upstream_dir:
        directory = (config_dir / upstream_dir).resolve()
        try:
            head = subprocess.run(
                ["git", "-C", str(directory), "rev-parse", "HEAD"],
                capture_output=True, text=True, timeout=10)
            if head.returncode == 0 and COMMIT_RE.match(head.stdout.strip()):
                upstream_captured["commit"] = head.stdout.strip()
                status = subprocess.run(
                    ["git", "-C", str(directory), "status", "--porcelain"],
                    capture_output=True, text=True, timeout=10)
                if status.returncode == 0:
                    upstream_captured["dirty_files"] = len(
                        [ln for ln in status.stdout.splitlines() if ln.strip()])
            else:
                upstream_captured["error"] = (
                    f"git rev-parse 失败（{directory} 可能不是 git 检出）")
        except (OSError, subprocess.TimeoutExpired) as exc:
            upstream_captured["error"] = f"采集上游 commit 失败：{exc}"

    return {
        "captured_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "packages": packages,
        "env_record": env_record,
        "upstream_captured": upstream_captured,
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _directory_digest(files: list) -> str | None:
    """目录聚合 SHA-256：对排序后的（相对路径、大小、逐文件哈希）求哈希。

    任一文件改名、增删或内容变化都会改变聚合值；空目录是确定的空哈希，
    不算未知。条目结构不合法（旧清单手改坏等）返回 None，按未知处理，
    不让 compare 崩溃、也不冒充一致。
    """
    if not isinstance(files, list):
        return None
    rows = []
    for item in files:
        if not isinstance(item, dict):
            return None
        rel, size, digest = item.get("path"), item.get("size"), item.get("sha256")
        if not isinstance(rel, str) or not rel \
                or not isinstance(size, int) or isinstance(size, bool) or size < 0 \
                or not isinstance(digest, str) or not digest:
            return None
        rows.append((rel, size, digest))
    aggregate = hashlib.sha256()
    for rel, size, digest in sorted(rows):
        aggregate.update(rel.encode("utf-8"))
        aggregate.update(b"\0")
        aggregate.update(str(size).encode("ascii"))
        aggregate.update(b"\0")
        aggregate.update(digest.encode("ascii", "replace"))
        aggregate.update(b"\n")
    return aggregate.hexdigest()


def describe_path(path: Path, display: str) -> dict:
    """产物/输入清单条目：存在性、大小、SHA-256（目录逐文件并给聚合哈希）。"""
    entry = {"path": display, "exists": path.exists()}
    if not entry["exists"]:
        return entry
    if path.is_dir():
        files = []
        for child in sorted(p for p in path.rglob("*") if p.is_file()):
            files.append({
                "path": str(child.relative_to(path)),
                "size": child.stat().st_size,
                "sha256": sha256_file(child),
            })
        entry.update({"type": "directory", "files": files,
                      "size": sum(f["size"] for f in files),
                      "sha256": _directory_digest(files)})
    else:
        entry.update({"type": "file", "size": path.stat().st_size,
                      "sha256": sha256_file(path)})
    return entry


def substitute(text: str, values: dict[str, str]) -> str:
    return TOKEN_RE.sub(lambda m: values.get(m.group(1), m.group(0)), text)


def resolve_plan(config: dict, config_path: Path, output_dir: Path) -> dict:
    config_dir = config_path.resolve().parent
    values = {
        "seed": "" if config.get("seed") is None else str(config["seed"]),
        "output_dir": str(output_dir.resolve()),
        "config_dir": str(config_dir),
        "run_name": config["name"],
    }
    cwd = (config_dir / substitute(config.get("cwd", "."), values)).resolve()
    return {
        "command": [substitute(arg, values) for arg in config["command"]],
        "cwd": str(cwd),
        "inputs": [substitute(p, values) for p in config["inputs"]],
        "outputs": [substitute(p, values) for p in config["outputs"]],
        "output_dir": str(output_dir.resolve()),
    }


def _resolve_artifact(display: str, cwd: Path) -> Path:
    path = Path(display)
    return path if path.is_absolute() else (cwd / path)


# ---------------------------------------------------------------- 记录草稿

def render_record_draft(config: dict, manifest: dict) -> str:
    env = manifest["environment"]
    upstream = config["upstream"]
    captured = env["upstream_captured"]
    commit = upstream.get("commit") or captured.get("commit")
    commit_text = commit if commit else "待补（配置与本地检出均未采集到，不编造）"
    if captured.get("dirty_files"):
        commit_text += f"（注意：上游检出有 {captured['dirty_files']} 个未提交改动文件）"
    packages = "、".join(
        f"{name} {version}" if version else f"{name} 待补（本机未安装/未采集到）"
        for name, version in env["packages"].items()) or "待补（配置未列 packages）"
    seed = config["seed"]
    seed_text = (f"种子 {seed}；运行入口另设 PYTHONHASHSEED={seed} 与 "
                 f"EXPERIMENT_SEED={seed}，训练/采样种子是否生效取决于命令本身，"
                 "须在记录中写清作用范围。" if seed is not None
                 else f"不适用/待补：{config.get('seed_note', '')}")

    def artifact_lines(entries):
        if not entries:
            return "- （配置未声明）"
        lines = []
        for e in entries:
            if not e["exists"]:
                lines.append(f"- {e['path']}：缺失（运行后未找到）")
            elif e.get("type") == "directory":
                lines.append(f"- {e['path']}/：{len(e['files'])} 个文件，"
                             f"共 {e['size']} 字节，目录聚合 SHA-256 {e.get('sha256')}，"
                             "逐文件 SHA-256 见 manifest.json")
            else:
                lines.append(f"- {e['path']}：{e['size']} 字节，SHA-256 {e['sha256']}")
        return "\n".join(lines)

    hyper = json.dumps(config["hyperparameters"], ensure_ascii=False, indent=2)
    return f"""<!-- experiment-record-draft: v1 -->
# {config['name']}：{config['purpose']}

> 本文件由 scripts/run_experiment.py 自动生成，是草稿不是正式记录：
> 补齐结果数字与结论、删净全部占位后，把首行标记改成
> `<!-- experiment-record: v1 -->` 并移入 docs/（或 docs/experiments/），
> 再跑 python3 scripts/check_records.py 校验。

日期：{manifest['started_at']}
状态：已运行（退出码 {manifest['exit_code']}，结论待人工填写）

## 实验目的与假设

{config['purpose']}

## 环境与版本

- 硬件/系统：{env['platform']}，{env['machine']}，CPU 核数 {env['cpu_count']}（GPU 情况待补）
- Python：{env['python_version']}（{env['python_executable']}）
- 关键依赖：{packages}
- 上游代码：{upstream.get('repo') or '待补（仓库地址未记录）'}，commit {commit_text}
- 环境采集时间：{env['captured_at']}

## 数据

- 来源：{config['data'].get('source') or '待补（来源未记录）'}
- 切片与规模：{config['data']['description']}
- 输入文件清单（大小与 SHA-256，运行前实测）：
{artifact_lines(manifest['inputs'])}

## 命令

工作目录：`{manifest['plan']['cwd']}`（配置：{manifest['config_path']}，
配置 SHA-256 {manifest['config_sha256']}）

```bash
{' '.join(manifest['plan']['command'])}
```

## 随机种子

{seed_text}

## 超参数

```json
{hyper}
```

与脚本默认值不同的项及理由：<待填写：逐项说明，或写「无，全部为配置显式值」>

## 结果

- 退出码：{manifest['exit_code']}；耗时：{manifest['duration_seconds']:.1f} 秒；
  状态：{manifest['status']}
- 标准输出/错误日志：stdout.log / stderr.log（与 manifest.json 同目录）
- 原始数字（loss 轨迹、评测表、生成原文，注明口径）：<待填写>

## 结论与边界

<待填写：结论一句话 + 证据对应；成立范围与不能外推之处；未回答的问题>

## 产物与原始记录

{artifact_lines(manifest['outputs'])}
- 运行清单：manifest.json（环境、输入/输出哈希、命令与退出码）

## 偏差与异常

<待填写：中断、重启、续训、与计划不一致之处；没有写「无」>
"""


# ---------------------------------------------------------------- 子命令

def default_output_dir(name: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return Path.cwd() / "runs" / f"{name}-{stamp}"


def _load_or_report(config_arg: str) -> tuple[dict | None, Path, list[str]]:
    path = Path(config_arg)
    config, problems = load_config(path)
    return config, path, problems


def _print_problems(problems: list[str]) -> None:
    print("校验失败：")
    for problem in problems:
        print(f"  - {problem}")


def cmd_validate(args) -> int:
    _, _, problems = _load_or_report(args.config)
    if problems:
        _print_problems(problems)
        return 2
    print(f"配置校验通过：{args.config}")
    return 0


def _plan_problems(config, plan, allow_missing_inputs: bool) -> list[str]:
    problems = []
    cwd = Path(plan["cwd"])
    if not cwd.is_dir():
        problems.append(f"工作目录不存在：{cwd}")
    if not allow_missing_inputs:
        for display in plan["inputs"]:
            if not _resolve_artifact(display, cwd).exists():
                problems.append(f"输入文件不存在：{display}（相对工作目录 {cwd}）")
    return problems


def cmd_dry_run(args) -> int:
    config, path, problems = _load_or_report(args.config)
    if problems:
        _print_problems(problems)
        return 2
    output_dir = Path(args.output_dir) if args.output_dir else default_output_dir(config["name"])
    plan = resolve_plan(config, path, output_dir)
    cwd = Path(plan["cwd"])
    preview = {
        "dry_run": True,
        "note": "未执行命令、未写任何文件；输入只查存在与大小，未算哈希",
        "plan": plan,
        "inputs_preview": [
            {"path": p,
             "exists": _resolve_artifact(p, cwd).exists(),
             "size": (_resolve_artifact(p, cwd).stat().st_size
                      if _resolve_artifact(p, cwd).is_file() else None)}
            for p in plan["inputs"]
        ],
        "environment_preview": capture_environment(config, path.resolve().parent),
    }
    print(json.dumps(preview, ensure_ascii=False, indent=2))
    problems = _plan_problems(config, plan, args.allow_missing_inputs)
    if problems:
        _print_problems(problems)
        return 2
    print("dry-run 通过：配置合法、命令与路径可解析（未实际运行）。")
    return 0


def cmd_run(args) -> int:
    config, path, problems = _load_or_report(args.config)
    if problems:
        _print_problems(problems)
        return 2
    output_dir = Path(args.output_dir) if args.output_dir else default_output_dir(config["name"])
    plan = resolve_plan(config, path, output_dir)
    problems = _plan_problems(config, plan, args.allow_missing_inputs)
    if problems:
        _print_problems(problems)
        return 2
    output_dir = Path(plan["output_dir"])
    if output_dir.exists() and not output_dir.is_dir():
        print(f"输出路径已存在且不是目录，拒绝覆盖：{output_dir}")
        return 2
    if output_dir.exists() and any(output_dir.iterdir()):
        print(f"输出目录已存在且非空，拒绝覆盖：{output_dir}")
        return 2
    output_dir.mkdir(parents=True, exist_ok=True)
    cwd = Path(plan["cwd"])

    environment = capture_environment(config, path.resolve().parent)
    inputs = [describe_path(_resolve_artifact(p, cwd), p) for p in plan["inputs"]]

    child_env = dict(os.environ)
    child_env["EXPERIMENT_NAME"] = config["name"]
    child_env["EXPERIMENT_OUTPUT_DIR"] = str(output_dir)
    if config["seed"] is not None:
        child_env["EXPERIMENT_SEED"] = str(config["seed"])
        child_env["PYTHONHASHSEED"] = str(config["seed"])

    started = datetime.now().astimezone()
    start = time.monotonic()
    exit_code, timed_out, interrupted = None, False, False
    with (output_dir / "stdout.log").open("w", encoding="utf-8") as out, \
            (output_dir / "stderr.log").open("w", encoding="utf-8") as err:
        try:
            proc = subprocess.run(
                plan["command"], cwd=cwd, env=child_env,
                stdout=out, stderr=err, timeout=config.get("timeout_seconds"))
            exit_code = proc.returncode
        except subprocess.TimeoutExpired:
            timed_out, exit_code = True, 124
        except KeyboardInterrupt:
            interrupted, exit_code = True, 130
        except OSError as exc:
            err.write(f"无法启动命令：{exc}\n")
            exit_code = 127
    duration = time.monotonic() - start
    finished = datetime.now().astimezone()

    outputs = [describe_path(_resolve_artifact(p, cwd), p) for p in plan["outputs"]]
    missing_outputs = [e["path"] for e in outputs if not e["exists"]]
    if timed_out:
        status = "timeout"
    elif interrupted:
        status = "interrupted"
    elif exit_code != 0:
        status = "failed"
    elif missing_outputs:
        status = "missing_outputs"
    else:
        status = "success"

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "name": config["name"],
        "status": status,
        "config_path": str(path.resolve()),
        "config_sha256": sha256_file(path.resolve()),
        "config": config,
        "plan": plan,
        "environment": environment,
        "inputs": inputs,
        "outputs": outputs,
        "started_at": started.isoformat(timespec="seconds"),
        "finished_at": finished.isoformat(timespec="seconds"),
        "duration_seconds": round(duration, 3),
        "exit_code": exit_code,
        "timed_out": timed_out,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output_dir / "record.md").write_text(
        render_record_draft(config, manifest), encoding="utf-8")

    print(f"运行结束：status={status} exit_code={exit_code} 耗时 {duration:.1f}s")
    print(f"清单：{output_dir / 'manifest.json'}")
    print(f"记录草稿（结论待人工填写）：{output_dir / 'record.md'}")
    if missing_outputs:
        print(f"声明的产物缺失：{', '.join(missing_outputs)}")
    if exit_code != 0:
        return exit_code if exit_code > 0 else 1
    return 3 if missing_outputs else 0


def _normalize_manifest_path(value, manifest: dict):
    """把清单里的本次运行绝对路径还原成 token，避免 compare 误报差异。

    两次运行的 output_dir 带不同时间戳、cwd 也可能不同；command 与
    输入/输出路径里嵌的这些前缀不是实验差异，对照前先规范化为
    {output_dir} / {cwd}。只替换完整路径前缀（后跟 / 或恰好相等），
    不动其他文本；哈希值本身不做任何处理。
    """
    if not isinstance(value, str):
        return value
    plan = manifest.get("plan") if isinstance(manifest.get("plan"), dict) else {}
    prefixes = [(plan.get("output_dir"), "{output_dir}"), (plan.get("cwd"), "{cwd}")]
    for prefix, token in sorted((p for p in prefixes if p), key=lambda p: -len(p[0])):
        if value == prefix:
            return token
        if value.startswith(prefix + "/"):
            return token + value[len(prefix):]
    return value


def _entry_digest(entry) -> str | None:
    """清单条目的可比哈希：文件用自身 sha256，目录用聚合哈希。

    旧版 manifest 的目录条目没有聚合 sha256，只有逐文件清单：按同一
    算法现算，旧清单也能对照；条目结构坏了返回 None（未知，不冒充一致）。
    """
    if not isinstance(entry, dict):
        return None
    digest = entry.get("sha256")
    if isinstance(digest, str) and digest:
        return digest
    if entry.get("exists") and entry.get("type") == "directory":
        return _directory_digest(entry.get("files"))
    return None


def _hash_map(entries, manifest: dict) -> dict:
    if not isinstance(entries, list):
        return {"<清单结构不合法>": None}
    result = {}
    for i, entry in enumerate(entries):
        if isinstance(entry, dict) and isinstance(entry.get("path"), str):
            result[_normalize_manifest_path(entry["path"], manifest)] = \
                _entry_digest(entry)
        else:
            result[f"<条目{i}结构不合法>"] = None
    return result


def _manifest_key_fields(manifest: dict) -> dict:
    config = manifest.get("config") if isinstance(manifest.get("config"), dict) else {}
    env = manifest.get("environment") \
        if isinstance(manifest.get("environment"), dict) else {}
    captured = env.get("upstream_captured") \
        if isinstance(env.get("upstream_captured"), dict) else {}
    upstream = config.get("upstream") \
        if isinstance(config.get("upstream"), dict) else {}
    plan = manifest.get("plan") if isinstance(manifest.get("plan"), dict) else {}
    command = plan.get("command")
    return {
        "command": ([_normalize_manifest_path(part, manifest) for part in command]
                    if isinstance(command, list) else command),
        "seed": config.get("seed"),
        "hyperparameters": config.get("hyperparameters"),
        "upstream_commit": upstream.get("commit") or captured.get("commit"),
        "python_version": env.get("python_version"),
        "platform": env.get("platform"),
        "packages": env.get("packages"),
        "input_hashes": _hash_map(manifest.get("inputs", []), manifest),
        "output_hashes": _hash_map(manifest.get("outputs", []), manifest),
        "exit_code": manifest.get("exit_code"),
    }


def cmd_compare(args) -> int:
    manifests = []
    for arg in (args.manifest_a, args.manifest_b):
        try:
            data = loads_json_no_duplicate_keys(
                Path(arg).read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, DuplicateJsonKeyError,
                json.JSONDecodeError) as exc:
            print(f"无法读取清单 {arg}：{exc}")
            return 2
        if not isinstance(data, dict):
            print(f"无法读取清单 {arg}：顶层必须是 JSON 对象（manifest.json）")
            return 2
        manifests.append(data)
    fields_a, fields_b = (_manifest_key_fields(m) for m in manifests)
    print("关键字段对照（只比清单，不判定结论；三档判定按规范人工作出）：")
    all_same = True
    for key in fields_a:
        value_a, value_b = fields_a[key], fields_b[key]
        # 哈希表里值为 None 表示该条目缺失/结构坏、哈希未知：两侧同为
        # None 也不能判一致，否则两次都缺产物会被宣称「全部一致无未知」。
        hash_unknown = key.endswith("_hashes") and any(
            isinstance(v, dict) and any(h is None for h in v.values())
            for v in (value_a, value_b))
        if value_a is None or value_b is None or hash_unknown:
            verdict = "未知（至少一侧未采集/待补）"
            all_same = False
        elif value_a == value_b:
            verdict = "一致"
        else:
            verdict = "不同"
            all_same = False
        print(f"  {key}: {verdict}")
        if verdict != "一致":
            print(f"    A: {json.dumps(value_a, ensure_ascii=False)}")
            print(f"    B: {json.dumps(value_b, ensure_ascii=False)}")
    print("结论：关键字段全部一致且无未知。" if all_same
          else "结论：存在差异或未知字段，不能仅凭清单宣称逐字节复现。")
    return 0 if all_same else 1


TEMPLATE_CONFIG = {
    "schema_version": 1,
    "name": "<实验名-slug，如 sft-balanced-v2>",
    "purpose": "<要回答的问题；预期；只改了哪个变量、对照组是什么>",
    "description": "<可选：一句话说明>",
    "cwd": "<工作目录，相对本配置文件所在目录，如 .. 或 ../minimind/trainer>",
    "command": ["<完整命令 argv，如 python3>", "<脚本>", "--seed", "{seed}"],
    "seed": 42,
    "seed_note": "<种子作用在哪几处、是否每题/每轮重置；seed 为 null 时写无随机性理由>",
    "inputs": ["<输入数据/权重路径，相对 cwd；可为空数组>"],
    "outputs": ["<产物路径，相对 cwd，可用 {output_dir}/xxx；可为空数组>"],
    "packages": ["torch", "transformers", "numpy"],
    "env_record": ["CUDA_VISIBLE_DEVICES"],
    "upstream": {
        "repo": "https://github.com/jingyaogong/minimind",
        "commit": "<上游 commit SHA；未知填 null 并在记录里标待补，不编造>",
    },
    "upstream_dir": "<可选：本地上游检出目录，相对配置目录；运行时自动采集 HEAD 与未提交改动数；不用填 null>",
    "data": {
        "source": "<数据集名/地址/版本或下载日期；未知填 null>",
        "description": "<切片规则与规模实测，写到别人能照着切出同一份>",
    },
    "hyperparameters": {"<参数名>": "<值；与脚本默认值不同的逐项写清>"},
    "timeout_seconds": None,
    "notes": "<可选：其他说明>",
}


def cmd_init(args) -> int:
    output = Path(args.output)
    if output.exists() and not args.force:
        print(f"文件已存在，拒绝覆盖（加 --force 才覆盖）：{output}")
        return 2
    config = json.loads(json.dumps(TEMPLATE_CONFIG))
    if args.name:
        if not NAME_RE.match(args.name):
            print(f"name {args.name!r} 须为小写 slug（字母/数字/-/_）")
            return 2
        config["name"] = args.name
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    print(f"已生成配置模板：{output}")
    print("填实全部占位后跑 validate / dry-run；占位未删净会被拦截。")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="统一实验运行入口（见文件头说明）")
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_init = sub.add_parser("init", help="生成实验配置模板")
    p_init.add_argument("--output", required=True)
    p_init.add_argument("--name")
    p_init.add_argument("--force", action="store_true")
    p_init.set_defaults(func=cmd_init)

    for name, func, help_text in (
            ("validate", cmd_validate, "只校验配置结构/必填/占位符"),
            ("dry-run", cmd_dry_run, "校验并打印执行计划，不运行、不写文件"),
            ("run", cmd_run, "实际运行并生成 manifest.json 与 record.md 草稿")):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--config", required=True)
        if name != "validate":
            p.add_argument("--output-dir", help="默认 runs/<name>-<时间戳>（相对当前目录）")
            p.add_argument("--allow-missing-inputs", action="store_true",
                           help="输入缺失也继续（默认拦截）")
        p.set_defaults(func=func)

    p_cmp = sub.add_parser("compare", help="对照两次运行的 manifest 关键字段")
    p_cmp.add_argument("manifest_a")
    p_cmp.add_argument("manifest_b")
    p_cmp.set_defaults(func=cmd_compare)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
