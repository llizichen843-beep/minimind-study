#!/usr/bin/env python3
"""scripts/check_records.py 的零依赖测试。

运行（仓库根目录）：python3 -m unittest discover -s tests -v
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import check_records as cr  # noqa: E402

GOOD_RECORD = """<!-- experiment-record: v1 -->
# 示例实验：种子是否影响结果

日期：2026-12-19（Asia/Shanghai）
状态：已完成

## 实验目的与假设

验证固定种子下两次运行是否一致；只改种子，其余不变。

## 环境与版本

- 硬件：纯 CPU；操作系统：Linux；Python：3.12.0
- 关键依赖：torch 2.6.0 CPU 版
- 上游代码：https://github.com/jingyaogong/minimind commit 0123456

## 数据

官方数据集前 480 条，文件 dataset/tiny.jsonl，md5 见产物节。

## 命令

```bash
python train.py --epochs 1 --batch_size 8
```

## 随机种子

种子 42，用于数据打乱与生成采样，每题重置。

## 超参数

batch 8、序列长 256、学习率 5e-4 余弦衰减、1 epoch 共 60 步。

## 结果

loss 8.95 到 7.04（示例数字，仅用于测试校验逻辑）。

## 结论与边界

固定种子下可复现；结论只适用于本机 CPU 与本数据规模。

## 产物与原始记录

权重 out/model.pth，日志 logs/train.log。

## 偏差与异常

无。
"""


class ValidateRecordTextTest(unittest.TestCase):
    def test_good_record_passes(self):
        self.assertEqual(cr.validate_record_text(GOOD_RECORD, "good.md"), [])

    def test_missing_section_blocked(self):
        text = GOOD_RECORD.replace("## 随机种子", "## 种子说明")
        problems = cr.validate_record_text(text, "bad.md")
        self.assertTrue(any("缺必填节「随机种子」" in p for p in problems), problems)

    def test_placeholder_blocked(self):
        text = GOOD_RECORD.replace("种子 42", "种子 <待定数值>")
        problems = cr.validate_record_text(text, "bad.md")
        self.assertTrue(any("占位符" in p for p in problems), problems)

    def test_todo_blocked(self):
        text = GOOD_RECORD.replace("无。", "TODO")
        problems = cr.validate_record_text(text, "bad.md")
        self.assertTrue(any("占位符" in p for p in problems), problems)

    def test_empty_section_blocked(self):
        text = GOOD_RECORD.replace("batch 8、序列长 256、学习率 5e-4 余弦衰减、1 epoch 共 60 步。\n", "")
        problems = cr.validate_record_text(text, "bad.md")
        self.assertTrue(any("「超参数」为空" in p for p in problems), problems)

    def test_seed_without_number_blocked(self):
        text = GOOD_RECORD.replace("种子 42，用于数据打乱与生成采样，每题重置。", "用了固定种子。")
        problems = cr.validate_record_text(text, "bad.md")
        self.assertTrue(any("随机种子" in p and "数值" in p for p in problems), problems)

    def test_seed_not_applicable_passes(self):
        text = GOOD_RECORD.replace(
            "种子 42，用于数据打乱与生成采样，每题重置。",
            "不适用：本实验为确定性计算，无随机环节。",
        )
        self.assertEqual(cr.validate_record_text(text, "ok.md"), [])

    def test_sections_only_inside_fence_blocked(self):
        # 必填节全贴在代码围栏里只是写法示例，渲染后不存在这些节，
        # 不得冒充完整严格记录。
        body = "\n".join(
            f"## {name}\n\n内容 42。\n" for name in cr.REQUIRED_SECTIONS)
        problems = cr.validate_record_text(
            f"# 记录\n\n```markdown\n{body}```\n", "fence.md")
        self.assertTrue(
            any("缺必填节「结果」" in p for p in problems), problems)

    def test_unclosed_fence_swallowing_sections_blocked(self):
        # 命令代码块漏写闭合围栏时，后续标题全被吞进代码块，
        # 渲染后同样不存在，须按缺节拦截而非放行。
        text = GOOD_RECORD.replace(
            "python train.py --epochs 1 --batch_size 8\n```\n",
            "python train.py --epochs 1 --batch_size 8\n")
        problems = cr.validate_record_text(text, "unclosed.md")
        self.assertTrue(
            any("缺必填节「结果」" in p for p in problems), problems)

    def test_duplicate_section_cannot_mask_placeholder(self):
        # 前一份「结果」留占位、后一份写实：旧实现后写覆盖先写而放行。
        text = GOOD_RECORD.replace(
            "loss 8.95 到 7.04（示例数字，仅用于测试校验逻辑）。",
            "<待填写>\n\n## 结果\n\nloss 8.95 到 7.04。")
        problems = cr.validate_record_text(text, "dup.md")
        self.assertTrue(any("重复出现" in p for p in problems), problems)
        self.assertTrue(any("占位符" in p for p in problems), problems)

    def test_duplicate_clean_section_blocked(self):
        text = GOOD_RECORD + "\n## 结果\n\n第二份结果。\n"
        problems = cr.validate_record_text(text, "dup2.md")
        self.assertTrue(
            any("「结果」重复出现 2 次" in p for p in problems), problems)

    def test_command_fence_content_counts_as_body(self):
        # 「命令」节只有命令代码块是合法写法，代码内容须计入正文；
        # 但空代码块不算节非空，代码块里的占位也照查。
        self.assertIn("train.py", cr.sections_of(GOOD_RECORD)["命令"])
        empty = GOOD_RECORD.replace(
            "python train.py --epochs 1 --batch_size 8\n", "")
        problems = cr.validate_record_text(empty, "empty-cmd.md")
        self.assertTrue(any("「命令」为空" in p for p in problems), problems)
        placeholder = GOOD_RECORD.replace(
            "python train.py --epochs 1 --batch_size 8", "<完整命令>")
        problems = cr.validate_record_text(placeholder, "ph-cmd.md")
        self.assertTrue(any("占位符" in p for p in problems), problems)

    def test_heading_inside_fence_does_not_split_section(self):
        sections = cr.sections_of(
            "## 命令\n\n```bash\n## 结果\necho hi\n```\n")
        self.assertEqual(list(sections), ["命令"])
        self.assertIn("echo hi", sections["命令"])

    def test_indented_and_closed_heading_passes(self):
        # CommonMark 允许至多 3 空格缩进与 ## 标题 ## 闭合式，
        # 不得误报缺节。
        text = GOOD_RECORD.replace("## 结果\n", "  ## 结果 ##\n")
        self.assertEqual(cr.validate_record_text(text, "ok.md"), [])


class CheckAllTest(unittest.TestCase):
    def _make_repo(self, root: Path) -> None:
        (root / "docs").mkdir(parents=True)
        (root / "templates").mkdir()
        (root / "README.md").write_text(
            "# 仓库\n\n见 [索引](docs/索引与结论汇总.md)。\n", encoding="utf-8"
        )
        (root / "docs" / "索引与结论汇总.md").write_text(
            "# 索引\n\n- [记录](记录.md)\n- [规范](规范.md)\n", encoding="utf-8"
        )
        (root / "docs" / "记录.md").write_text("# 旧记录\n\n叙事体，不做严格校验。\n", encoding="utf-8")
        (root / "docs" / "规范.md").write_text("# 规范\n", encoding="utf-8")
        template = "<!-- experiment-record-template: v1 -->\n# 模板\n\n" + "\n\n".join(
            f"## {name}\n\n<填写>" for name in cr.REQUIRED_SECTIONS
        )
        (root / "templates" / "实验记录模板.md").write_text(template, encoding="utf-8")

    def test_minimal_repo_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_repo(root)
            problems, stats = cr.check_all(root)
            self.assertEqual(problems, [])
            self.assertEqual(stats["strict"], 0)

    def test_template_section_inside_fence_blocked(self):
        # 模板必填节只出现在代码围栏示例里同样不算数。
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_repo(root)
            template = root / "templates" / "实验记录模板.md"
            text = template.read_text(encoding="utf-8").replace(
                "## 结果\n\n<填写>", "```markdown\n## 结果\n\n<填写>\n```")
            template.write_text(text, encoding="utf-8")
            problems, _ = cr.check_all(root)
            self.assertTrue(
                any("模板缺必填节「结果」" in p for p in problems), problems)

    def test_broken_link_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_repo(root)
            (root / "README.md").write_text("# 仓库\n\n[坏链](docs/不存在.md)\n", encoding="utf-8")
            problems, _ = cr.check_all(root)
            self.assertTrue(any("断链" in p for p in problems), problems)

    def test_duplicate_reference_definition_first_wins(self):
        # 与 check_links 同口径：同名引用定义渲染取第一条，首条断链
        # 不得被后写的有效定义掩盖。
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_repo(root)
            (root / "README.md").write_text(
                "# 仓库\n\n[记录][r]\n\n"
                "[r]: docs/不存在.md\n[r]: docs/记录.md\n",
                encoding="utf-8")
            problems, _ = cr.check_all(root)
            self.assertTrue(
                any("断链" in p and "不存在.md" in p for p in problems), problems)

    def test_nested_bracket_link_text_broken_blocked(self):
        # 与 check_links 同口径：链接文字含嵌套方括号时外层断链
        # 不得漏检，图片套链接的内层图片同样照查。
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_repo(root)
            (root / "README.md").write_text(
                "# 仓库\n\n[见 [记录]](docs/不存在.md) "
                "[![图](docs/图.png)](docs/也不存在.md)\n",
                encoding="utf-8")
            problems, _ = cr.check_all(root)
            self.assertTrue(any("不存在.md" in p for p in problems), problems)
            self.assertTrue(any("也不存在.md" in p for p in problems), problems)
            self.assertTrue(any("图.png" in p for p in problems), problems)

    def test_unindexed_doc_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_repo(root)
            (root / "docs" / "新记录.md").write_text("# 新\n", encoding="utf-8")
            problems, _ = cr.check_all(root)
            self.assertTrue(any("未被索引" in p for p in problems), problems)

    def test_strict_record_in_experiments_dir_blocked_when_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_repo(root)
            exp = root / "docs" / "experiments"
            exp.mkdir()
            (exp / "半成品.md").write_text("# 半成品\n\n## 结果\n\n还没写完。\n", encoding="utf-8")
            problems, stats = cr.check_all(root)
            self.assertEqual(stats["strict"], 1)
            self.assertTrue(any("缺必填节" in p for p in problems), problems)

    def test_unindexed_experiments_record_blocked(self):
        # 子目录里的完整严格记录若没被索引链接到，就是孤儿，必须拦截。
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_repo(root)
            exp = root / "docs" / "experiments"
            exp.mkdir()
            (exp / "孤儿记录.md").write_text(GOOD_RECORD, encoding="utf-8")
            problems, stats = cr.check_all(root)
            self.assertEqual(stats["strict"], 1)
            self.assertTrue(
                any("未被索引" in p and "experiments/孤儿记录.md" in p for p in problems),
                problems,
            )

    def test_unindexed_deep_subdir_doc_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_repo(root)
            deep = root / "docs" / "notes" / "2026"
            deep.mkdir(parents=True)
            (deep / "深层笔记.md").write_text("# 深层\n", encoding="utf-8")
            problems, _ = cr.check_all(root)
            self.assertTrue(
                any("未被索引" in p and "notes/2026/深层笔记.md" in p for p in problems),
                problems,
            )

    def test_indexed_subdir_record_passes_and_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_repo(root)
            exp = root / "docs" / "experiments"
            exp.mkdir()
            (exp / "已索引记录.md").write_text(GOOD_RECORD, encoding="utf-8")
            index = root / "docs" / "索引与结论汇总.md"
            index.write_text(
                index.read_text(encoding="utf-8")
                + "- [已索引记录](experiments/已索引记录.md)\n",
                encoding="utf-8",
            )
            problems, stats = cr.check_all(root)
            self.assertEqual(problems, [])
            # 索引页 + 记录 + 规范 + 子目录记录，docs 计数须含子目录。
            self.assertEqual(stats["docs"], 4)
            self.assertEqual(stats["strict"], 1)

    def test_nested_experiments_record_is_strict(self):
        # docs/experiments/ 之下再嵌一层，仍是严格记录，格式不全须拦截；
        # 同时它被索引链接到，排除「未被索引」干扰。
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_repo(root)
            nested = root / "docs" / "experiments" / "2026"
            nested.mkdir(parents=True)
            (nested / "半成品.md").write_text("# 半成品\n\n## 结果\n\n还没写完。\n", encoding="utf-8")
            index = root / "docs" / "索引与结论汇总.md"
            index.write_text(
                index.read_text(encoding="utf-8")
                + "- [半成品](experiments/2026/半成品.md)\n",
                encoding="utf-8",
            )
            problems, stats = cr.check_all(root)
            self.assertEqual(stats["strict"], 1)
            self.assertTrue(any("缺必填节" in p for p in problems), problems)
            self.assertFalse(any("未被索引" in p for p in problems), problems)

    def test_template_missing_section_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_repo(root)
            (root / "templates" / "实验记录模板.md").write_text("# 模板\n\n## 结果\n", encoding="utf-8")
            problems, _ = cr.check_all(root)
            self.assertTrue(any("模板缺必填节" in p for p in problems), problems)


def _valid_config(name="nested-exp", command=None, cwd="../.."):
    return {
        "schema_version": 1,
        "name": name,
        "purpose": "测试子目录配置校验覆盖（示例，非实验结论）。",
        "command": command or ["python3", "-c", "print(1)"],
        "seed": 42,
        "seed_note": "示例种子。",
        "inputs": [],
        "outputs": [],
        "packages": [],
        "upstream": {"repo": "https://github.com/jingyaogong/minimind", "commit": None},
        "data": {"source": None, "description": "无数据集，仅测试校验逻辑。"},
        "hyperparameters": {},
        "cwd": cwd,
    }


class ConfigsScriptsSubdirTest(unittest.TestCase):
    """configs/ 与 scripts/ 子目录不得逃逸校验（与 docs 子目录同标准）。"""

    def _repo(self, root: Path) -> None:
        CheckAllTest()._make_repo(root)

    def test_nested_config_invalid_json_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self._repo(root)
            deep = root / "configs" / "sft" / "2026"; deep.mkdir(parents=True)
            (deep / "bad.json").write_text("{不是 JSON", encoding="utf-8")
            problems, stats = cr.check_all(root)
            self.assertEqual(stats["configs"], 1)
            self.assertTrue(any("configs/sft/2026/bad.json" in p and "JSON" in p for p in problems), problems)

    def test_config_duplicate_json_key_blocked(self):
        # 与 run_experiment 同口径：seed 写两遍不得靠后值静默覆盖放行。
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self._repo(root)
            (root / "configs").mkdir()
            text = json.dumps(_valid_config(), ensure_ascii=False)
            self.assertIn('"seed": 42', text)
            (root / "configs" / "dup.json").write_text(
                text.replace('"seed": 42', '"seed": 42, "seed": 43', 1),
                encoding="utf-8")
            problems, _ = cr.check_all(root)
            self.assertTrue(
                any("configs/dup.json" in p and "重复键" in p
                    and "'seed'" in p for p in problems), problems)

    def test_nested_config_placeholder_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self._repo(root)
            deep = root / "configs" / "sft"; deep.mkdir(parents=True)
            cfg = _valid_config(); cfg["purpose"] = "<要回答的问题>"
            (deep / "tpl.json").write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
            problems, _ = cr.check_all(root)
            self.assertTrue(any("configs/sft/tpl.json" in p and "占位符" in p for p in problems), problems)

    def test_nested_valid_config_and_script_pass_and_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self._repo(root)
            deep = root / "configs" / "sft"; deep.mkdir(parents=True)
            (deep / "ok.json").write_text(json.dumps(_valid_config(), ensure_ascii=False), encoding="utf-8")
            sdir = root / "scripts" / "helpers"; sdir.mkdir(parents=True)
            (sdir / "util.py").write_text("x = 1\n", encoding="utf-8")
            problems, stats = cr.check_all(root)
            self.assertEqual(problems, [])
            self.assertEqual((stats["configs"], stats["scripts"]), (1, 1))

    def test_nested_script_syntax_error_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self._repo(root)
            sdir = root / "scripts" / "helpers" / "deep"; sdir.mkdir(parents=True)
            (sdir / "bad.py").write_text("def broken(:\n", encoding="utf-8")
            problems, stats = cr.check_all(root)
            self.assertEqual(stats["scripts"], 1)
            self.assertTrue(any("scripts/helpers/deep/bad.py" in p and "语法" in p for p in problems), problems)

    def test_orphan_files_in_configs_and_scripts_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self._repo(root)
            (root / "configs" / "sft").mkdir(parents=True)
            (root / "configs" / "sft" / "notes.txt").write_text("游离说明\n", encoding="utf-8")
            (root / "scripts").mkdir()
            (root / "scripts" / "helper.sh").write_text("echo hi\n", encoding="utf-8")
            problems, _ = cr.check_all(root)
            self.assertTrue(any("孤儿" in p and "configs/sft/notes.txt" in p for p in problems), problems)
            self.assertTrue(any("孤儿" in p and "scripts/helper.sh" in p for p in problems), problems)

    def test_pycache_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self._repo(root)
            cache = root / "scripts" / "__pycache__"; cache.mkdir(parents=True)
            (cache / "x.cpython-312.pyc").write_bytes(b"\x00\x01")
            problems, stats = cr.check_all(root)
            self.assertEqual(problems, [])
            self.assertEqual(stats["scripts"], 0)

    def test_duplicate_config_name_across_subdirs_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self._repo(root)
            (root / "configs" / "a").mkdir(parents=True)
            (root / "configs" / "b").mkdir(parents=True)
            for sub in ("a", "b"):
                cfg = _valid_config(name="same-exp")
                (root / "configs" / sub / "exp.json").write_text(
                    json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
            problems, _ = cr.check_all(root)
            self.assertTrue(any("重名" in p and "same-exp" in p for p in problems), problems)

    def test_config_referencing_missing_script_blocked(self):
        # command 里的 .py 脚本引用按 cwd（相对配置目录）解析，不存在即断引用。
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self._repo(root)
            deep = root / "configs" / "sft"; deep.mkdir(parents=True)
            cfg = _valid_config(command=["python3", "scripts/not_there.py"])
            (deep / "exp.json").write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
            problems, _ = cr.check_all(root)
            self.assertTrue(any("引用" in p and "scripts/not_there.py" in p for p in problems), problems)

    def test_config_referencing_existing_nested_script_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self._repo(root)
            deep = root / "configs" / "sft"; deep.mkdir(parents=True)
            sdir = root / "scripts" / "helpers"; sdir.mkdir(parents=True)
            (sdir / "train.py").write_text("print(1)\n", encoding="utf-8")
            cfg = _valid_config(command=["python3", "scripts/helpers/train.py"])
            (deep / "exp.json").write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
            problems, _ = cr.check_all(root)
            self.assertEqual(problems, [])


class LinkBoundaryParityTest(unittest.TestCase):
    """check_records 与 check_links 同一链接口径：代码示例不误报、
    绝对路径拦截、大写后缀严格记录不逃逸。"""

    def _repo(self, root: Path) -> None:
        CheckAllTest()._make_repo(root)

    def test_code_example_links_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self._repo(root)
            (root / "docs" / "规范.md").write_text(
                "# 规范\n\n示例：`[示例](不存在.md)`\n\n"
                "```markdown\n[示例](也不存在.md)\n```\n",
                encoding="utf-8")
            problems, _ = cr.check_all(root)
            self.assertEqual(problems, [])

    def test_absolute_path_link_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self._repo(root)
            target = root / "docs" / "记录.md"
            (root / "README.md").write_text(
                f"# 仓库\n\n[记录]({target})\n", encoding="utf-8")
            problems, _ = cr.check_all(root)
            self.assertTrue(any("越界" in p for p in problems), problems)

    def test_uppercase_md_strict_record_blocked_when_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self._repo(root)
            exp = root / "docs" / "experiments"; exp.mkdir()
            (exp / "半成品.MD").write_text("# 半成品\n\n## 结果\n\n还没写完。\n",
                                           encoding="utf-8")
            index = root / "docs" / "索引与结论汇总.md"
            index.write_text(index.read_text(encoding="utf-8")
                             + "- [半成品](experiments/半成品.MD)\n", encoding="utf-8")
            problems, stats = cr.check_all(root)
            self.assertEqual(stats["strict"], 1)
            self.assertTrue(any("缺必填节" in p for p in problems), problems)


class NonUtf8Test(unittest.TestCase):
    """非 UTF-8 文件须报成问题清单，不得 traceback 崩溃：文档、索引、
    模板、配置 JSON、脚本 .py、旧记录审计同口径，且一处坏不掩盖其余。"""

    def _repo(self, root: Path) -> None:
        CheckAllTest()._make_repo(root)

    def test_non_utf8_doc_config_and_script_all_reported_in_one_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self._repo(root)
            (root / "docs" / "记录.md").write_bytes("# 记录\n".encode("gbk"))
            (root / "configs").mkdir(); (root / "scripts").mkdir()
            (root / "configs" / "bad.json").write_bytes(b'{"name": "\xff"}')
            (root / "scripts" / "bad.py").write_bytes("# 中文注释\n".encode("gbk"))
            problems, stats = cr.check_all(root)
            for label in ("docs/记录.md", "configs/bad.json", "scripts/bad.py"):
                self.assertTrue(
                    any("UTF-8" in p and label in p for p in problems), problems)
            self.assertEqual((stats["configs"], stats["scripts"]), (1, 1))

    def test_non_utf8_index_and_templates_reported_without_spam(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self._repo(root)
            (root / "docs" / "索引与结论汇总.md").write_bytes("# 索引\n".encode("gbk"))
            (root / "templates" / "实验记录模板.md").write_bytes("# 模板\n".encode("gbk"))
            (root / "templates" / "experiment-config.json").write_bytes(b'{"name": "\xff"}')
            problems, _ = cr.check_all(root)
            for label in ("索引与结论汇总.md", "实验记录模板.md", "experiment-config.json"):
                self.assertTrue(
                    any("UTF-8" in p and label in p for p in problems), problems)
            # 索引读不了无法判孤儿、模板读不了无法判缺节：不得连带误报刷屏。
            self.assertFalse(any("未被索引" in p for p in problems), problems)
            self.assertFalse(any("模板缺必填节" in p for p in problems), problems)

    def test_non_utf8_legacy_record_reported_not_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self._repo(root)
            (root / "docs" / "SFT对照实验.md").write_bytes("# 旧记录\n".encode("gbk"))
            lines = cr.legacy_report(root)
            self.assertTrue(
                any("SFT对照实验.md" in line and "UTF-8" in line for line in lines), lines)


class HtmlLinkParityTest(unittest.TestCase):
    """与 check_links.py 保持同一链接口径：HTML 相对链接同样查，
    查询串按文件部分判存。"""

    def test_html_links_and_query_string(self):
        text = ('<a href="记录.md?plain=1">记录</a> '
                "<img src='图.png'> [外链](https://example.com)")
        self.assertEqual(cr._links_in_text(text), ["记录.md", "图.png"])


if __name__ == "__main__":
    unittest.main()
