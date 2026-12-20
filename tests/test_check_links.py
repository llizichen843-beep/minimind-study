#!/usr/bin/env python3
"""scripts/check_links.py 的零依赖测试：子目录索引覆盖与链接有效性。

运行（仓库根目录）：python3 -m unittest discover -s tests -v
"""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import check_links as cl  # noqa: E402


class CheckLinksTest(unittest.TestCase):
    def _make_repo(self, root: Path) -> None:
        (root / "docs" / "experiments").mkdir(parents=True)
        (root / "README.md").write_text(
            "# 仓库\n\n见 [索引](docs/索引与结论汇总.md)。\n", encoding="utf-8"
        )
        (root / "docs" / "索引与结论汇总.md").write_text(
            "# 索引\n\n- [记录](记录.md)\n"
            "- [子目录记录](experiments/子目录记录.md)\n",
            encoding="utf-8",
        )
        (root / "docs" / "记录.md").write_text("# 记录\n", encoding="utf-8")
        (root / "docs" / "experiments" / "子目录记录.md").write_text(
            "# 子目录记录\n\n回到 [索引](../索引与结论汇总.md)。\n",
            encoding="utf-8",
        )

    def test_indexed_subdir_doc_passes_and_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_repo(root)
            problems, stats = cl.check_all(root)
            self.assertEqual(problems, [])
            # 索引页 + 记录 + 子目录记录，计数须含子目录。
            self.assertEqual(stats["docs"], 3)

    def test_unindexed_subdir_doc_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_repo(root)
            (root / "docs" / "experiments" / "孤儿.md").write_text(
                "# 孤儿\n", encoding="utf-8"
            )
            problems, _ = cl.check_all(root)
            self.assertTrue(
                any("未被索引" in p and "experiments/孤儿.md" in p for p in problems),
                problems,
            )

    def test_broken_link_inside_subdir_doc_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_repo(root)
            (root / "docs" / "experiments" / "子目录记录.md").write_text(
                "# 子目录记录\n\n[坏链](../不存在.md)\n", encoding="utf-8"
            )
            problems, _ = cl.check_all(root)
            self.assertTrue(
                any("断链" in p and "experiments/子目录记录.md" in p for p in problems),
                problems,
            )


if __name__ == "__main__":
    unittest.main()
