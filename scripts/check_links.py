#!/usr/bin/env python3
"""检查全部 Markdown 的相对链接，并确认 docs/ 每篇记录都被索引。

覆盖范围含子目录：README 与 docs/ 之下任意层级（如 docs/experiments/）
的相对链接都须指向存在的文件，docs/ 子目录里的记录若未被索引页链接到
同样按孤儿拦截。记录格式（必填节等）由 check_records.py 校验。

用法（仓库根目录）：python3 scripts/check_links.py
退出码 0 = 全部通过；1 = 有断链或未索引的记录。
只用标准库，无第三方依赖。
"""

import re
import sys
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parent.parent
LINK_RE = re.compile(r"\[[^\]]*\]\(([^)]+)\)")


def relative_links(md_file: Path) -> list[str]:
    text = md_file.read_text(encoding="utf-8")
    links = []
    for target in LINK_RE.findall(text):
        target = target.strip().split("#", 1)[0]
        if not target or "://" in target or target.startswith(("mailto:", "#")):
            continue
        links.append(unquote(target))
    return links


def check_all(root: Path) -> tuple[list[str], dict[str, int]]:
    problems: list[str] = []
    stats = {"links": 0, "docs": 0}
    index = root / "docs" / "索引与结论汇总.md"
    docs = sorted((root / "docs").rglob("*.md"))
    stats["docs"] = len(docs)

    for md_file in [root / "README.md", *docs]:
        if not md_file.exists():
            problems.append(f"缺失文件：{md_file.relative_to(root)}")
            continue
        for link in relative_links(md_file):
            stats["links"] += 1
            if not (md_file.parent / link).resolve().exists():
                problems.append(f"断链：{md_file.relative_to(root)} -> {link}")

    if index.exists():
        indexed = {
            (index.parent / link).resolve()
            for link in relative_links(index)
        }
        for doc in docs:
            if doc.resolve() != index.resolve() and doc.resolve() not in indexed:
                problems.append(f"未被索引：{doc.relative_to(root)}")
    else:
        problems.append("缺失文件：docs/索引与结论汇总.md")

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
