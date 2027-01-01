#!/usr/bin/env python3
"""检查全部 Markdown 的相对链接，并确认 docs/ 每篇记录都被索引。

覆盖范围含子目录：README 与 docs/ 之下任意层级（如 docs/experiments/）
的相对链接都须指向仓库内存在的文件（绝对路径、指向仓库外算越界链接，
本机存在也拦截），docs/ 子目录里的记录若未被索引页链接到同样按孤儿
拦截；.MD / .markdown 大写或长后缀同样纳入。代码块与行内代码里的
链接写法示例不查，引用式链接按定义解析（只写定义未引用不算已索引）。
记录格式（必填节等）由 check_records.py 校验。

用法（仓库根目录）：python3 scripts/check_links.py
退出码 0 = 全部通过；1 = 有断链、未索引的记录或非 UTF-8 编码文件
（编码错误报进问题清单并继续查其余文件，不 traceback 崩溃）。
只用标准库，无第三方依赖。
"""

import re
import sys
from html import unescape as html_unescape
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parent.parent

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


def check_all(root: Path) -> tuple[list[str], dict[str, int]]:
    problems: list[str] = []
    stats = {"links": 0, "docs": 0}
    index = root / "docs" / "索引与结论汇总.md"
    docs = markdown_files(root / "docs")
    stats["docs"] = len(docs)

    texts: dict[Path, str] = {}
    for md_file in [root / "README.md", *docs]:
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

    if not index.exists():
        problems.append("缺失文件：docs/索引与结论汇总.md")
    elif index in texts:
        indexed = indexed_targets(root, index, texts[index])
        for doc in docs:
            if doc.resolve() != index.resolve() and doc.resolve() not in indexed:
                problems.append(f"未被索引：{doc.relative_to(root)}")
    # 索引页非 UTF-8 时编码错误已报，无法判孤儿，不连带误报全仓未索引。

    return problems, stats


def main() -> int:
    problems, stats = check_all(ROOT)
    if problems:
        print("检查失败：")
        for p in problems:
            print(f"  - {p}")
        return 1
    print(
        f"检查通过：{stats['links']} 条相对链接全部有效，"
        f"docs/ 共 {stats['docs']} 篇（含索引页与子目录）均已索引。"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
