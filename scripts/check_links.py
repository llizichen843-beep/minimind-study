#!/usr/bin/env python3
"""检查 README 与索引页的相对链接，并确认 docs/ 每篇记录都被索引。

用法（仓库根目录）：python3 scripts/check_links.py
退出码 0 = 全部通过；1 = 有断链或未索引的记录。
只用标准库，无第三方依赖。
"""

import re
import sys
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parent.parent
INDEX = ROOT / "docs" / "索引与结论汇总.md"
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


def main() -> int:
    problems: list[str] = []
    checked = 0
    for md_file in [ROOT / "README.md", INDEX]:
        if not md_file.exists():
            problems.append(f"缺失文件：{md_file.relative_to(ROOT)}")
            continue
        for link in relative_links(md_file):
            checked += 1
            if not (md_file.parent / link).resolve().exists():
                problems.append(f"断链：{md_file.relative_to(ROOT)} -> {link}")

    if INDEX.exists():
        indexed = {
            (INDEX.parent / link).resolve()
            for link in relative_links(INDEX)
        }
        for doc in sorted((ROOT / "docs").glob("*.md")):
            if doc.resolve() != INDEX.resolve() and doc.resolve() not in indexed:
                problems.append(f"未被索引：docs/{doc.name}")

    if problems:
        print("检查失败：")
        for p in problems:
            print(f"  - {p}")
        return 1
    docs = len(list((ROOT / "docs").glob("*.md")))
    print(f"检查通过：{checked} 条相对链接全部有效，docs/ 共 {docs} 篇（含索引页）均已索引。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
