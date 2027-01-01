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


class LinkParsingBoundaryTest(unittest.TestCase):
    """链接解析边界：代码示例不算链接，合法 Markdown 写法不误报，
    越界/绝对路径不放行，大写后缀文档不逃逸索引覆盖。"""

    def _repo(self, root: Path) -> None:
        CheckLinksTest()._make_repo(root)

    def test_links_in_code_fence_and_inline_code_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self._repo(root)
            (root / "README.md").write_text(
                "# 仓库\n\n见 [索引](docs/索引与结论汇总.md)。\n\n"
                "链接写法示例：`[示例](不存在.md)`\n\n"
                "```markdown\n[示例](也不存在.md)\n```\n",
                encoding="utf-8")
            problems, _ = cl.check_all(root)
            self.assertEqual(problems, [])

    def test_titled_angle_and_scheme_links_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self._repo(root)
            (root / "docs" / "索引与结论汇总.md").write_text(
                "# 索引\n\n"
                '- [记录](记录.md "记录标题")\n'
                "- [子目录记录](<experiments/子目录记录.md>)\n"
                "- [电话](tel:+8600000000000) [邮件](mailto:a@example.com)\n",
                encoding="utf-8")
            problems, stats = cl.check_all(root)
            self.assertEqual(problems, [])
            self.assertEqual(stats["docs"], 3)

    def test_broken_html_link_and_img_blocked(self):
        # 原生 HTML 链接 GitHub 照样渲染，旧写法只认 Markdown 语法整条漏检。
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self._repo(root)
            (root / "docs" / "记录.md").write_text(
                '# 记录\n\n<a href="不存在.md">坏链</a>\n'
                "<img src='不存在.png'>\n",
                encoding="utf-8")
            problems, _ = cl.check_all(root)
            self.assertTrue(
                any("断链" in p and "不存在.md" in p for p in problems), problems)
            self.assertTrue(
                any("断链" in p and "不存在.png" in p for p in problems), problems)

    def test_html_index_link_counts_and_external_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self._repo(root)
            (root / "docs" / "索引与结论汇总.md").write_text(
                "# 索引\n\n"
                '- <a href="记录.md">记录</a>\n'
                '- <A HREF = "experiments/子目录记录.md">子目录记录</A>\n'
                '- <a href="https://example.com/x.md">外链</a>\n'
                '- <img src="data:image/png;base64,AAAA">\n'
                '- `<a href="示例.md">代码示例不查</a>`\n',
                encoding="utf-8")
            problems, _ = cl.check_all(root)
            self.assertEqual(problems, [])

    def test_query_string_and_html_entity_targets_pass(self):
        # ?plain=1 是 GitHub 的渲染参数、&amp; 是实体写法，
        # 都应按文件部分判存，不得误报断链。
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self._repo(root)
            (root / "docs" / "a&b.md").write_text("# 实体名\n", encoding="utf-8")
            (root / "docs" / "索引与结论汇总.md").write_text(
                "# 索引\n\n"
                "- [记录](记录.md?plain=1)\n"
                "- [子目录记录](experiments/子目录记录.md?plain=1#L1)\n"
                "- [实体名](a&amp;b.md)\n",
                encoding="utf-8")
            problems, _ = cl.check_all(root)
            self.assertEqual(problems, [])

    def test_reference_style_index_links_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self._repo(root)
            (root / "docs" / "索引与结论汇总.md").write_text(
                "# 索引\n\n- [记录][r1]\n- [子目录记录][]\n\n"
                "[r1]: 记录.md\n[子目录记录]: experiments/子目录记录.md\n",
                encoding="utf-8")
            problems, _ = cl.check_all(root)
            self.assertEqual(problems, [])

    def test_broken_reference_target_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self._repo(root)
            (root / "docs" / "记录.md").write_text(
                "# 记录\n\n见 [别处][gone]。\n\n[gone]: 不存在.md\n",
                encoding="utf-8")
            problems, _ = cl.check_all(root)
            self.assertTrue(any("断链" in p and "不存在.md" in p for p in problems), problems)

    def test_duplicate_reference_definition_first_wins(self):
        # CommonMark/GitHub 渲染取第一条定义，后写的同名定义不生效。
        # 首条断链、次条有效时不得静默放行；首条有效、次条断链时
        # 渲染链接是好的，也不得误报。
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self._repo(root)
            (root / "README.md").write_text(
                "# 仓库\n\n[记录][r]\n\n"
                "[r]: docs/不存在.md\n[r]: docs/记录.md\n",
                encoding="utf-8")
            problems, _ = cl.check_all(root)
            self.assertTrue(
                any("断链" in p and "不存在.md" in p for p in problems), problems)
            (root / "README.md").write_text(
                "# 仓库\n\n[记录][r]\n\n"
                "[r]: docs/记录.md\n[r]: docs/不存在.md\n",
                encoding="utf-8")
            problems, _ = cl.check_all(root)
            self.assertEqual(problems, [])

    def test_duplicate_reference_definition_cannot_fake_index(self):
        # 索引页同名定义首条指向别处、次条指向孤儿：渲染后孤儿
        # 并未被链接到，不能凭不生效的次条定义冒充已索引。
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self._repo(root)
            (root / "docs" / "孤儿.md").write_text("# 孤儿\n", encoding="utf-8")
            index = root / "docs" / "索引与结论汇总.md"
            index.write_text(
                index.read_text(encoding="utf-8")
                + "\n- [孤儿][r]\n\n[r]: 记录.md\n[r]: 孤儿.md\n",
                encoding="utf-8")
            problems, _ = cl.check_all(root)
            self.assertTrue(
                any("未被索引" in p and "孤儿.md" in p for p in problems), problems)

    def test_unused_reference_definition_does_not_index(self):
        # 只写定义、没在正文引用，渲染后没有链接，不能算已索引。
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self._repo(root)
            (root / "docs" / "孤儿.md").write_text("# 孤儿\n", encoding="utf-8")
            index = root / "docs" / "索引与结论汇总.md"
            index.write_text(index.read_text(encoding="utf-8") + "\n[孤儿]: 孤儿.md\n",
                             encoding="utf-8")
            problems, _ = cl.check_all(root)
            self.assertTrue(any("未被索引" in p and "孤儿.md" in p for p in problems), problems)

    def test_absolute_path_link_blocked(self):
        # 绝对路径在本机存在也放行不得：GitHub 上必然断链，且泄漏本地路径。
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self._repo(root)
            target = root / "docs" / "记录.md"
            (root / "README.md").write_text(
                f"# 仓库\n\n[记录]({target})\n", encoding="utf-8")
            problems, _ = cl.check_all(root)
            self.assertTrue(any("越界" in p for p in problems), problems)

    def test_parent_escape_to_existing_outside_file_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"; root.mkdir(); self._repo(root)
            (Path(tmp) / "outside.md").write_text("# 仓外\n", encoding="utf-8")
            (root / "README.md").write_text(
                "# 仓库\n\n[仓外](../outside.md)\n", encoding="utf-8")
            problems, _ = cl.check_all(root)
            self.assertTrue(any("越界" in p and "outside.md" in p for p in problems), problems)

    def test_uppercase_md_suffix_doc_must_be_indexed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self._repo(root)
            (root / "docs" / "大写后缀.MD").write_text("# 大写\n", encoding="utf-8")
            problems, stats = cl.check_all(root)
            self.assertEqual(stats["docs"], 4)
            self.assertTrue(
                any("未被索引" in p and "大写后缀.MD" in p for p in problems), problems)


class NonUtf8Test(unittest.TestCase):
    """非 UTF-8 文档（如 GBK 存的中文）须报成问题清单，不得 traceback
    崩溃并掩盖其他文件的问题；索引页本身读不了时不得误报全仓未索引。"""

    def _repo(self, root: Path) -> None:
        CheckLinksTest()._make_repo(root)

    def test_non_utf8_doc_reported_and_other_problems_still_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self._repo(root)
            (root / "docs" / "记录.md").write_bytes("# 记录\n".encode("gbk"))
            (root / "README.md").write_text(
                "# 仓库\n\n[坏链](docs/不存在.md)\n", encoding="utf-8")
            problems, _ = cl.check_all(root)
            self.assertTrue(
                any("UTF-8" in p and "docs/记录.md" in p for p in problems), problems)
            self.assertTrue(any("断链" in p for p in problems), problems)

    def test_non_utf8_index_reported_without_orphan_spam(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self._repo(root)
            (root / "docs" / "索引与结论汇总.md").write_bytes("# 索引\n".encode("gbk"))
            problems, _ = cl.check_all(root)
            self.assertTrue(
                any("UTF-8" in p and "索引与结论汇总.md" in p for p in problems), problems)
            self.assertFalse(any("未被索引" in p for p in problems), problems)


class BalancedParenLinkTest(unittest.TestCase):
    """内联链接目标含平衡括号（file(1).md）须被查到：旧正则整条漏检，
    指向不存在文件的断链会静默放行。"""

    def test_broken_paren_link_reported_and_existing_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); CheckLinksTest()._make_repo(root)
            (root / "README.md").write_text(
                "# 仓库\n\n[记录](docs/记录(1).md)\n", encoding="utf-8")
            problems, _ = cl.check_all(root)
            self.assertTrue(any("断链" in p for p in problems), problems)
            (root / "docs" / "记录(1).md").write_text("# 记录\n", encoding="utf-8")
            (root / "docs" / "索引与结论汇总.md").write_text(
                "# 索引\n\n- [记录](记录.md)\n- [子](experiments/子目录记录.md)\n"
                "- [带括号](记录(1).md)\n", encoding="utf-8")
            problems, _ = cl.check_all(root)
            self.assertEqual(problems, [])


class NestedBracketLinkTextTest(unittest.TestCase):
    """链接文字含一层嵌套方括号（[见 [记录]](...)、图片套链接
    [![图](图.png)](页.md)）须被查到：旧正则 [^\\]]* 整条漏检，
    外层断链静默放行；嵌套图片也不得因外层匹配被吞掉。"""

    def test_nested_bracket_text_broken_blocked_and_existing_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); CheckLinksTest()._make_repo(root)
            (root / "README.md").write_text(
                "# 仓库\n\n[见 [记录]](docs/不存在.md)\n", encoding="utf-8")
            problems, _ = cl.check_all(root)
            self.assertTrue(
                any("断链" in p and "不存在.md" in p for p in problems), problems)
            (root / "README.md").write_text(
                "# 仓库\n\n[见 [记录]](docs/记录.md)\n", encoding="utf-8")
            problems, _ = cl.check_all(root)
            self.assertEqual(problems, [])

    def test_image_inside_link_both_targets_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); CheckLinksTest()._make_repo(root)
            (root / "README.md").write_text(
                "# 仓库\n\n[![图](docs/图.png)](docs/不存在.md)\n",
                encoding="utf-8")
            problems, _ = cl.check_all(root)
            self.assertTrue(any("图.png" in p for p in problems), problems)
            self.assertTrue(any("不存在.md" in p for p in problems), problems)
            (root / "README.md").write_text(
                "# 仓库\n\n[![图](docs/记录.md)](docs/索引与结论汇总.md)\n",
                encoding="utf-8")
            problems, _ = cl.check_all(root)
            self.assertEqual(problems, [])


if __name__ == "__main__":
    unittest.main()
