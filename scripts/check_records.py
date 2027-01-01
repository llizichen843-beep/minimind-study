#!/usr/bin/env python3
"""校验实验记录完整性、相对链接与索引覆盖。只用标准库，无第三方依赖。

用法（仓库根目录）：
    python3 scripts/check_records.py                  # 常规校验，退出码 0/1
    python3 scripts/check_records.py --legacy-report  # 额外打印旧记录字段审计（仅提示，不拦截）

规则：
- 全部 Markdown（README、docs/、templates/，后缀大小写不敏感，.MD /
  .markdown 同样纳入）的相对链接必须指向仓库内存在的文件：绝对路径与
  指向仓库外算越界链接（本机存在也拦截，GitHub 上必然断链）；代码块与
  行内代码里的链接写法示例不查，引用式链接按定义解析，只写定义未引用
  不算链接、不能冒充已被索引；
- docs/ 下每篇文档（含子目录，如 docs/experiments/）必须被
  docs/索引与结论汇总.md 链接到（索引页自身除外），子目录孤儿同样拦截；
- templates/实验记录模板.md 必须包含全部必填节；
- 严格记录（首行含 `experiment-record: v1` 标记，或位于 docs/experiments/
  之下任意层级）
  必须包含全部必填节、每节非空、不留 `<...>` / TODO / 待填写 占位，
  且「随机种子」节须给出数值或明确写「不适用」；必填节须是围栏代码块
  之外的真标题（代码块里贴的节标题示例不算数、未闭合围栏吞掉的后续
  标题同样不算），同一必填节不得重复出现（后一份不得掩盖前一份的
  占位/空缺）；节内代码块内容计入正文（「命令」节可只有命令代码块），
  代码块里的占位同样拦截。
- 旧记录（规范出台前的叙事体记录）不做严格拦截；其字段缺口由 --legacy-report
  如实列出，待补信息不替作者编造。
- configs/ 之下任意层级的 *.json 实验配置按 run_experiment 的 schema 严格校验
  （必填、类型、占位符拦截、未知字段、seed 与 {token} 规则），子目录配置
  不得逃逸；JSON 重复键（任意层级）拦截，防后值静默覆盖前值；配置 name
  全仓不得重名（跨子目录亦然，防运行记录混淆）；
  command 中引用的 .py 脚本须按 cwd（相对配置目录）解析存在，断引用拦截；
  templates/experiment-config.json 只查结构与类型、允许占位符（模板本身），
  缺失时由文档链接检查兜底拦截。
- scripts/ 之下任意层级的 *.py 必须能通过 Python 语法解析。
- 上述全部文件须为 UTF-8 编码：非 UTF-8（如 GBK）报进问题清单并继续
  查其余文件，不 traceback 崩溃；索引/模板读不了时不连带误报未索引/缺节。
- configs/、scripts/ 下的非 .json / 非 .py 文件（__pycache__ 除外）按孤儿
  文件拦截：未被任何校验覆盖的文件不许悄悄躺在仓库里，说明文档放 docs/。
"""

import ast
import json
import re
import sys
from html import unescape as html_unescape
from pathlib import Path
from urllib.parse import unquote

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_experiment as rex  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
INDEX = ROOT / "docs" / "索引与结论汇总.md"
TEMPLATE = ROOT / "templates" / "实验记录模板.md"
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


# 链接解析口径（check_links.py 与 check_records.py 保持一致）：
# - 围栏代码块（``` / ~~~）与行内代码里的 [示例](...) 是写法示例，不是链接，不查；
# - 内联链接支持尖括号目标 <路径> 与可选标题 (路径 "标题")；
# - 引用式链接 [文字][标签] / [标签][] / [标签] 按定义解析，只写定义未引用
#   不算链接（渲染后不存在），更不能冒充已被索引；同名定义重复时渲染取
#   第一条（CommonMark 规则），后写的同名定义不生效、不得掩盖首条断链；
#   脚注 [^1] 不算链接；
# - 带 scheme 的目标（https:、mailto:、tel: 等）与协议相对 //、纯锚点 # 不查；
# - 原生 HTML 的 <a href> / <img src> 等相对目标同样查（GitHub 照样渲染，
#   旧写法只认 Markdown 语法，HTML 断链整条漏检）；目标带 ?plain=1 等
#   查询串或 #锚点 时按文件部分判存，&amp; 等实体先解码；
# - 文档发现按后缀大小写不敏感（.md / .MD / .markdown 都算，GitHub 均渲染）。
SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")
FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})\s*(.*)$")
INLINE_CODE_RE = re.compile(r"(`+)(?:(?!\1)[\s\S])*?\1")
REF_DEF_RE = re.compile(
    r"^ {0,3}\[([^\]]+)\]:\s*(<[^<>\n]*>|\S+)"
    r"(?:\s+(?:\"[^\"]*\"|'[^']*'|\([^)]*\)))?\s*$", re.M)
# 裸目标允许一层平衡括号（file(1).md 是合法文件名）；旧写法 [^\s()]+ 遇括号
# 整条链接匹配失败、断链静默漏检。链接文字同理允许一层嵌套方括号
# （[见 [记录]](...)、图片套链接 [![图](图.png)](页.md)）：旧写法
# [^\]]* 遇嵌套 ] 整条匹配失败，外层断链静默漏检；嵌套在文字里的
# 图片/链接另行递归查（见 _links_in_text），不得因外层匹配被吞掉。
_LINK_TEXT = r"(?:[^\[\]]|\[[^\[\]]*\])*"
LINK_TOKEN_RE = re.compile(
    r"!?\[(?P<inline_text>" + _LINK_TEXT + r")\]\(\s*"
    r"(?P<inline><[^<>\n]*>|(?:[^\s()]+|\([^\s()]*\))+)"
    r"(?:\s+(?:\"[^\"]*\"|'[^']*'|\([^)]*\)))?\s*\)"
    r"|!?\[(?P<ref_text>" + _LINK_TEXT + r")\]\[(?P<ref_label>[^\]]*)\]"
    r"|!?\[(?P<shortcut>(?:[^\[\]]|\[[^\[\]]*\])+)\]")
HTML_LINK_RE = re.compile(
    r"<\s*(?:a|img|link|source|video|audio|iframe)\b[^>]*?"
    r"\b(?:href|src)\s*=\s*(?:\"([^\"]*)\"|'([^']*)'|([^\s>]+))",
    re.IGNORECASE)


def _strip_fenced_code(text: str) -> str:
    lines, kept, fence = text.splitlines(), [], None
    for line in lines:
        match = FENCE_RE.match(line)
        if fence is None:
            if match:
                fence = match.group(1)
                continue
            kept.append(line)
        elif match and match.group(1)[0] == fence[0] \
                and len(match.group(1)) >= len(fence) and not match.group(2).strip():
            fence = None
    return "\n".join(kept)


def _clean_target(target: str) -> str | None:
    target = target.strip()
    if target.startswith("<") and target.endswith(">"):
        target = target[1:-1].strip()
    target = html_unescape(target).split("#", 1)[0].split("?", 1)[0]
    if not target or target.startswith("//") or SCHEME_RE.match(target):
        return None
    return unquote(target)


def _read_utf8(path: Path, label: str) -> tuple[str | None, str | None]:
    """读 UTF-8 文本：非 UTF-8（如 GBK 存的中文）返回问题说明而非抛
    UnicodeDecodeError——校验器须把编码错误报进问题清单并继续查其余
    文件，traceback 崩溃会掩盖其他问题、也指不出是哪个文件。"""
    try:
        return path.read_text(encoding="utf-8"), None
    except UnicodeDecodeError as exc:
        return None, (f"编码错误：{label} 不是 UTF-8 编码（{exc}），"
                      "请转码为 UTF-8 后再校验")


def _links_in_text(text: str,
                   _definitions: dict[str, str] | None = None) -> list[str]:
    text = _strip_fenced_code(text)
    definitions: dict[str, str] = dict(_definitions) if _definitions else {}
    for label, target in REF_DEF_RE.findall(text):
        if not label.startswith("^"):
            # 同名定义首条生效，后写的不得覆盖（见上方口径说明）。
            definitions.setdefault(" ".join(label.split()).casefold(), target)
    text = REF_DEF_RE.sub("", text)
    text = INLINE_CODE_RE.sub("", text)
    links = []
    for match in LINK_TOKEN_RE.finditer(text):
        if match.group("inline") is not None:
            target = match.group("inline")
            text_part = match.group("inline_text")
        elif match.group("ref_label") is not None:
            label = match.group("ref_label") or match.group("ref_text")
            target = definitions.get(" ".join(label.split()).casefold())
            text_part = match.group("ref_text")
        else:
            label = match.group("shortcut")
            target = None if label.startswith("^") else definitions.get(
                " ".join(label.split()).casefold())
            text_part = label
        # 无定义的引用/快捷方式不是链接（渲染为原文），但文字里嵌套的
        # 图片/链接仍会渲染，照查；外层目标是 scheme/锚点时同理。
        if target is not None:
            cleaned = _clean_target(target)
            if cleaned is not None:
                links.append(cleaned)
        if "[" in text_part:
            links.extend(_links_in_text(text_part, definitions))
    for match in HTML_LINK_RE.finditer(text):
        target = next(g for g in match.groups() if g is not None)
        cleaned = _clean_target(target)
        if cleaned is not None:
            links.append(cleaned)
    return links


def relative_links(md_file: Path) -> list[str]:
    """单文件相对链接；非 UTF-8 时抛 UnicodeDecodeError（check_all 走
    _read_utf8 把它报成问题清单，不在此静默放行成无链接）。"""
    return _links_in_text(md_file.read_text(encoding="utf-8"))


def markdown_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.rglob("*")
                  if p.is_file() and p.suffix.lower() in {".md", ".markdown"})


def link_problem(root: Path, md_file: Path, link: str) -> str | None:
    """单条相对链接的问题（None = 通过）：绝对路径与指向仓库外都算越界，
    本机存在也放行不得——GitHub 上必然断链，还会泄漏本地路径。"""
    label = md_file.relative_to(root)
    if Path(link).is_absolute():
        return f"越界链接：{label} -> {link}（绝对路径在 GitHub 上必然断链，改相对路径）"
    resolved = (md_file.parent / link).resolve()
    root_resolved = root.resolve()
    if resolved != root_resolved and root_resolved not in resolved.parents:
        return f"越界链接：{label} -> {link}（指向仓库外文件，改相对路径或移入仓库）"
    if not resolved.exists():
        return f"断链：{label} -> {link}"
    return None


def indexed_targets(root: Path, index: Path,
                    text: str | None = None) -> set[Path]:
    targets = set()
    links = _links_in_text(text) if text is not None else relative_links(index)
    for link in links:
        if Path(link).is_absolute():
            continue
        resolved = (index.parent / link).resolve()
        if root.resolve() in resolved.parents or resolved == root.resolve():
            targets.add(resolved)
    return targets


HEADING_RE = re.compile(r"^ {0,3}##[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$")


def _parse_sections(text: str) -> tuple[dict[str, str], dict[str, int]]:
    """按围栏外的 `## 标题` 切节，返回 ({标题: 正文}, {标题: 出现次数})。

    围栏代码块里的 `## ...` 是示例/命令注释，不是节标题：整篇必填节
    只贴在代码块里不得冒充完整记录，未闭合围栏之后被吞掉的标题同理。
    节内代码块的行保留在正文里（「命令」节可只有命令代码块，占位在
    代码块里也照查）。同名节重复出现时正文合并而非后写覆盖先写，
    前一份的占位不会被后一份掩盖；次数另行返回供校验拦截重复节。
    标题允许至多 3 空格缩进与 `## 标题 ##` 闭合式（CommonMark），
    4 空格缩进是缩进代码块、不算标题。
    """
    sections: dict[str, str] = {}
    counts: dict[str, int] = {}
    current: str | None = None
    body: list[str] = []
    fence: str | None = None

    def flush() -> None:
        if current is None:
            return
        merged = "\n".join(body).strip()
        if current in sections:
            sections[current] = (sections[current] + "\n" + merged).strip()
        else:
            sections[current] = merged

    for line in text.splitlines():
        fence_match = FENCE_RE.match(line)
        if fence is not None:
            if fence_match and fence_match.group(1)[0] == fence[0] \
                    and len(fence_match.group(1)) >= len(fence) \
                    and not fence_match.group(2).strip():
                fence = None  # 围栏定界行不计正文，空代码块不算节非空
            else:
                body.append(line)
            continue
        if fence_match:
            fence = fence_match.group(1)
            continue
        heading = HEADING_RE.match(line)
        if heading:
            flush()
            current = heading.group(1).strip()
            counts[current] = counts.get(current, 0) + 1
            body = []
        else:
            body.append(line)
    flush()
    return sections, counts


def sections_of(text: str) -> dict[str, str]:
    """按 `## 标题` 切节，返回 {标题: 正文}（口径见 _parse_sections）。"""
    return _parse_sections(text)[0]


def validate_record_text(text: str, label: str) -> list[str]:
    """严格校验一篇实验记录，返回问题清单（空 = 通过）。"""
    problems: list[str] = []
    sections, counts = _parse_sections(text)
    for name in REQUIRED_SECTIONS:
        if counts.get(name, 0) > 1:
            problems.append(
                f"{label}：必填节「{name}」重复出现 {counts[name]} 次，"
                "合并为一节（后一份不得掩盖前一份的占位/空缺）")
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


def is_strict_record(path: Path, root: Path, text: str | None = None) -> bool:
    if root / "docs" / "experiments" in path.parents:
        return True
    if text is None:
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            return False  # 编码错误由 check_all 的 _read_utf8 报进问题清单
    head = text[:500]
    return STRICT_MARKER in head and "experiment-record-template" not in head


def check_configs_and_scripts(root: Path) -> tuple[list[str], dict[str, int]]:
    """校验实验配置（configs/ 任意层级严格、模板查结构）与 scripts/ 任意层级脚本语法。"""
    problems: list[str] = []
    stats = {"configs": 0, "scripts": 0}

    config_template = root / "templates" / "experiment-config.json"
    if config_template.exists():
        try:
            data = rex.loads_json_no_duplicate_keys(
                config_template.read_text(encoding="utf-8"))
            problems += rex.validate_config(
                data, label="templates/experiment-config.json", template=True)
        except rex.DuplicateJsonKeyError as exc:
            problems.append(f"templates/experiment-config.json：{exc}")
        except UnicodeDecodeError as exc:
            problems.append(
                f"编码错误：templates/experiment-config.json 不是 UTF-8 编码"
                f"（{exc}），请转码为 UTF-8 后再校验")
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
                data = rex.loads_json_no_duplicate_keys(
                    entry.read_text(encoding="utf-8"))
            except rex.DuplicateJsonKeyError as exc:
                problems.append(f"{label}：{exc}")
                continue
            except UnicodeDecodeError as exc:
                problems.append(
                    f"编码错误：{label} 不是 UTF-8 编码（{exc}），"
                    "请转码为 UTF-8 后再校验")
                continue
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
            except UnicodeDecodeError as exc:
                problems.append(
                    f"编码错误：{label} 不是 UTF-8 编码（{exc}），"
                    "请转码为 UTF-8 后再校验")
            except SyntaxError as exc:
                problems.append(f"{label}：Python 语法错误（{exc}）")
    return problems, stats


def check_all(root: Path) -> tuple[list[str], dict[str, int]]:
    problems: list[str] = []
    stats = {"links": 0, "docs": 0, "strict": 0, "configs": 0, "scripts": 0}

    md_files = [root / "README.md"]
    for sub in ("docs", "templates"):
        md_files += markdown_files(root / sub)
    texts: dict[Path, str] = {}
    for md_file in md_files:
        if not md_file.exists():
            problems.append(f"缺失文件：{md_file.relative_to(root)}")
            continue
        text, problem = _read_utf8(md_file, str(md_file.relative_to(root)))
        if problem is not None:
            problems.append(problem)
            continue
        texts[md_file] = text
        for link in _links_in_text(text):
            stats["links"] += 1
            problem = link_problem(root, md_file, link)
            if problem:
                problems.append(problem)

    index = root / "docs" / "索引与结论汇总.md"
    docs = markdown_files(root / "docs")
    stats["docs"] = len(docs)
    if not index.exists():
        problems.append("缺失文件：docs/索引与结论汇总.md")
    elif index in texts:
        indexed = indexed_targets(root, index, texts[index])
        for doc in docs:
            if doc.resolve() != index.resolve() and doc.resolve() not in indexed:
                problems.append(f"未被索引：{doc.relative_to(root)}")
    # 索引页非 UTF-8 时编码错误已报，无法判孤儿，不连带误报全仓未索引。

    template = root / "templates" / "实验记录模板.md"
    if not template.exists():
        problems.append("缺失文件：templates/实验记录模板.md")
    elif template in texts:
        t_sections, t_counts = _parse_sections(texts[template])
        for name in REQUIRED_SECTIONS:
            if name not in t_sections:
                problems.append(f"模板缺必填节「{name}」")
            elif t_counts.get(name, 0) > 1:
                problems.append(f"模板必填节「{name}」重复出现 {t_counts[name]} 次")
    # 模板非 UTF-8 时编码错误已报，不连带误报缺全部必填节。

    for md_file in md_files:
        text = texts.get(md_file)
        if text is not None and md_file != template \
                and is_strict_record(md_file, root, text):
            stats["strict"] += 1
            label = str(md_file.relative_to(root))
            problems += validate_record_text(text, label)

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
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            lines.append(
                f"  {name}：不是 UTF-8 编码，无法审计（{exc}），请转码为 UTF-8")
            continue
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
