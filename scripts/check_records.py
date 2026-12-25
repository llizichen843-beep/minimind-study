#!/usr/bin/env python3
"""校验实验记录完整性、相对链接与索引覆盖。只用标准库，无第三方依赖。

用法（仓库根目录）：
    python3 scripts/check_records.py                  # 常规校验，退出码 0/1
    python3 scripts/check_records.py --legacy-report  # 额外打印旧记录字段审计（仅提示，不拦截）

规则：
- 全部 Markdown（README、docs/、templates/）的相对链接必须指向存在的文件；
- docs/ 下每篇文档（含子目录，如 docs/experiments/）必须被
  docs/索引与结论汇总.md 链接到（索引页自身除外），子目录孤儿同样拦截；
- templates/实验记录模板.md 必须包含全部必填节；
- 严格记录（首行含 `experiment-record: v1` 标记，或位于 docs/experiments/
  之下任意层级）
  必须包含全部必填节、每节非空、不留 `<...>` / TODO / 待填写 占位，
  且「随机种子」节须给出数值或明确写「不适用」。
- 旧记录（规范出台前的叙事体记录）不做严格拦截；其字段缺口由 --legacy-report
  如实列出，待补信息不替作者编造。
- configs/ 之下任意层级的 *.json 实验配置按 run_experiment 的 schema 严格校验
  （必填、类型、占位符拦截、未知字段、seed 与 {token} 规则），子目录配置
  不得逃逸；配置 name 全仓不得重名（跨子目录亦然，防运行记录混淆）；
  command 中引用的 .py 脚本须按 cwd（相对配置目录）解析存在，断引用拦截；
  templates/experiment-config.json 只查结构与类型、允许占位符（模板本身），
  缺失时由文档链接检查兜底拦截。
- scripts/ 之下任意层级的 *.py 必须能通过 Python 语法解析。
- configs/、scripts/ 下的非 .json / 非 .py 文件（__pycache__ 除外）按孤儿
  文件拦截：未被任何校验覆盖的文件不许悄悄躺在仓库里，说明文档放 docs/。
"""

import ast
import json
import re
import sys
from pathlib import Path
from urllib.parse import unquote

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_experiment as rex  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
INDEX = ROOT / "docs" / "索引与结论汇总.md"
TEMPLATE = ROOT / "templates" / "实验记录模板.md"
LINK_RE = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
STRICT_MARKER = "experiment-record: v1"
PLACEHOLDER_RE = re.compile(r"<[^>\n]{1,60}>|TODO|待填写|XXX")

REQUIRED_SECTIONS = [
    "实验目的与假设",
    "环境与版本",
    "数据",
    "命令",
    "随机种子",
    "超参数",
    "结果",
    "结论与边界",
    "产物与原始记录",
    "偏差与异常",
]

# 规范出台前的实验类记录（精读系列是代码阅读笔记，不按实验记录审计）。
LEGACY_EXPERIMENTS = [
    "minimind上手走读.md",
    "SFT对照实验.md",
    "平衡数据SFT对照.md",
    "生成参数对照实验.md",
    "扩增预训练续训实验.md",
    "强基座SFT对照.md",
    "实验复现核查.md",
]

# 旧记录审计的启发式字段探测：只判断「文中是否出现」，不判断数值对错。
LEGACY_FIELDS = {
    "环境/版本": re.compile(r"torch \d|PyTorch \d|transformers \d"),
    "完整命令": re.compile(r"```bash"),
    "随机种子": re.compile(r"seed|种子", re.I),
    "数据来源/切片": re.compile(r"数据集|jsonl|条数据|条文本|条对话"),
    "超参数": re.compile(r"batch|learning_rate|学习率|temperature", re.I),
    "结果数字": re.compile(r"loss|0/8|重复率", re.I),
    "结论边界": re.compile(r"结论|边界|上限|不能|不现实"),
    "产物哈希": re.compile(r"md5|sha-?256", re.I),
    "上游commit": re.compile(r"commit [0-9a-f]{7,40}"),
    "Python版本": re.compile(r"[Pp]ython 3\.\d+"),
}


def relative_links(md_file: Path) -> list[str]:
    links = []
    for target in LINK_RE.findall(md_file.read_text(encoding="utf-8")):
        target = target.strip().split("#", 1)[0]
        if not target or "://" in target or target.startswith(("mailto:", "#")):
            continue
        links.append(unquote(target))
    return links


def sections_of(text: str) -> dict[str, str]:
    """按 `## 标题` 切节，返回 {标题: 正文}。"""
    parts = re.split(r"^## +(.+?)\s*$", text, flags=re.M)
    sections: dict[str, str] = {}
    for i in range(1, len(parts) - 1, 2):
        sections[parts[i].strip()] = parts[i + 1].strip()
    return sections


def validate_record_text(text: str, label: str) -> list[str]:
    """严格校验一篇实验记录，返回问题清单（空 = 通过）。"""
    problems: list[str] = []
    sections = sections_of(text)
    for name in REQUIRED_SECTIONS:
        body = sections.get(name)
        if body is None:
            problems.append(f"{label}：缺必填节「{name}」")
            continue
        if not body:
            problems.append(f"{label}：必填节「{name}」为空")
            continue
        hit = PLACEHOLDER_RE.search(body)
        if hit:
            problems.append(f"{label}：必填节「{name}」仍有占位符 {hit.group(0)!r}")
    seed_body = sections.get("随机种子", "")
    if seed_body and not re.search(r"\d", seed_body) and "不适用" not in seed_body:
        problems.append(f"{label}：「随机种子」须给出数值，或明确写「不适用」并说明理由")
    return problems


def is_strict_record(path: Path, root: Path) -> bool:
    if root / "docs" / "experiments" in path.parents:
        return True
    head = path.read_text(encoding="utf-8")[:500]
    return STRICT_MARKER in head and "experiment-record-template" not in head


def check_configs_and_scripts(root: Path) -> tuple[list[str], dict[str, int]]:
    """校验实验配置（configs/ 任意层级严格、模板查结构）与 scripts/ 任意层级脚本语法。"""
    problems: list[str] = []
    stats = {"configs": 0, "scripts": 0}

    config_template = root / "templates" / "experiment-config.json"
    if config_template.exists():
        try:
            data = json.loads(config_template.read_text(encoding="utf-8"))
            problems += rex.validate_config(
                data, label="templates/experiment-config.json", template=True)
        except json.JSONDecodeError as exc:
            problems.append(f"templates/experiment-config.json：不是合法 JSON（{exc}）")

    configs_dir = root / "configs"
    seen_names: dict[str, str] = {}
    if configs_dir.is_dir():
        for entry in sorted(configs_dir.rglob("*")):
            if not entry.is_file() or "__pycache__" in entry.parts:
                continue
            label = str(entry.relative_to(root))
            if entry.suffix != ".json":
                problems.append(
                    f"孤儿文件：{label}（configs/ 只收 .json 实验配置，"
                    "未被校验覆盖的文件请移入 docs/ 或删除）")
                continue
            stats["configs"] += 1
            try:
                data = json.loads(entry.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                problems.append(f"{label}：不是合法 JSON（{exc}）")
                continue
            problems += rex.validate_config(data, label=label)
            if not isinstance(data, dict):
                continue
            name = data.get("name")
            if isinstance(name, str) and name:
                if name in seen_names:
                    problems.append(
                        f"配置重名：{label} 与 {seen_names[name]} 的 name 同为 "
                        f"{name!r}（跨子目录亦不得重名，防运行记录混淆）")
                else:
                    seen_names[name] = label
            # command 引用的 .py 脚本按 cwd（相对配置目录，缺省为配置目录
            # 本身，与 run_experiment 一致）解析；带 {token} 或绝对路径的
            # 引用运行时才定，不在此猜测。
            cwd = data.get("cwd") if isinstance(data.get("cwd"), str) else "."
            command = data.get("command")
            if isinstance(command, list):
                for token in command:
                    if (isinstance(token, str) and token.endswith(".py")
                            and "{" not in token and not Path(token).is_absolute()):
                        if not (entry.parent / cwd / token).resolve().exists():
                            problems.append(
                                f"{label}：command 引用的脚本不存在：{token}"
                                f"（按 cwd={cwd!r} 相对配置目录解析）")

    scripts_dir = root / "scripts"
    if scripts_dir.is_dir():
        for entry in sorted(scripts_dir.rglob("*")):
            if not entry.is_file() or "__pycache__" in entry.parts:
                continue
            label = str(entry.relative_to(root))
            if entry.suffix != ".py":
                problems.append(
                    f"孤儿文件：{label}（scripts/ 只收 .py 脚本，"
                    "未被校验覆盖的文件请移入 docs/ 或删除）")
                continue
            stats["scripts"] += 1
            try:
                ast.parse(entry.read_text(encoding="utf-8"), filename=str(entry))
            except SyntaxError as exc:
                problems.append(f"{label}：Python 语法错误（{exc}）")
    return problems, stats


def check_all(root: Path) -> tuple[list[str], dict[str, int]]:
    problems: list[str] = []
    stats = {"links": 0, "docs": 0, "strict": 0, "configs": 0, "scripts": 0}

    md_files = [root / "README.md"]
    for sub in ("docs", "templates"):
        md_files += sorted((root / sub).rglob("*.md"))
    for md_file in md_files:
        if not md_file.exists():
            problems.append(f"缺失文件：{md_file.relative_to(root)}")
            continue
        for link in relative_links(md_file):
            stats["links"] += 1
            if not (md_file.parent / link).resolve().exists():
                problems.append(f"断链：{md_file.relative_to(root)} -> {link}")

    index = root / "docs" / "索引与结论汇总.md"
    docs = sorted((root / "docs").rglob("*.md"))
    stats["docs"] = len(docs)
    if index.exists():
        indexed = {(index.parent / link).resolve() for link in relative_links(index)}
        for doc in docs:
            if doc.resolve() != index.resolve() and doc.resolve() not in indexed:
                problems.append(f"未被索引：{doc.relative_to(root)}")
    else:
        problems.append("缺失文件：docs/索引与结论汇总.md")

    template = root / "templates" / "实验记录模板.md"
    if template.exists():
        t_sections = sections_of(template.read_text(encoding="utf-8"))
        for name in REQUIRED_SECTIONS:
            if name not in t_sections:
                problems.append(f"模板缺必填节「{name}」")
    else:
        problems.append("缺失文件：templates/实验记录模板.md")

    for md_file in md_files:
        if md_file.exists() and md_file != template and is_strict_record(md_file, root):
            stats["strict"] += 1
            label = str(md_file.relative_to(root))
            problems += validate_record_text(md_file.read_text(encoding="utf-8"), label)

    config_problems, config_stats = check_configs_and_scripts(root)
    problems += config_problems
    stats.update(config_stats)

    return problems, stats


def legacy_report(root: Path) -> list[str]:
    lines = ["旧记录字段审计（启发式探测，仅提示待补，不拦截、不编造）："]
    for name in LEGACY_EXPERIMENTS:
        path = root / "docs" / name
        if not path.exists():
            lines.append(f"  {name}：文件缺失")
            continue
        text = path.read_text(encoding="utf-8")
        missing = [f for f, rx in LEGACY_FIELDS.items() if not rx.search(text)]
        lines.append(f"  {name}：待补/未显式记录 -> {'、'.join(missing) if missing else '无'}")
    return lines


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    problems, stats = check_all(ROOT)
    if "--legacy-report" in argv:
        print("\n".join(legacy_report(ROOT)))
    if problems:
        print("检查失败：")
        for p in problems:
            print(f"  - {p}")
        return 1
    print(
        f"检查通过：{stats['links']} 条相对链接全部有效，docs/ 共 {stats['docs']} 篇"
        f"（含索引页与子目录）均已索引，模板必填节齐全，严格记录 {stats['strict']} 篇全部合格，"
        f"实验配置 {stats['configs']} 份与脚本 {stats['scripts']} 个校验通过。"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
