#!/usr/bin/env python3
"""scripts/run_experiment.py 与 check_records 配置校验的零依赖测试。

运行（仓库根目录）：python3 -m unittest discover -s tests -v
"""

import copy
import hashlib
import io
import json
import math
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import check_records as cr  # noqa: E402
import run_experiment as rex  # noqa: E402

GOOD_CONFIG = {
    "schema_version": 1,
    "name": "smoke-test",
    "purpose": "验证运行入口；只改种子，对照组为种子 43。",
    "cwd": ".",
    "command": ["python3", "-c",
                "import pathlib, sys; pathlib.Path(sys.argv[1]).write_text(sys.argv[2])",
                "{output_dir}/out.txt", "{seed}"],
    "seed": 42,
    "seed_note": "经 {seed} 传入命令。",
    "inputs": ["input.txt"],
    "outputs": ["{output_dir}/out.txt"],
    "packages": ["definitely-not-installed-pkg-xyz"],
    "upstream": {"repo": "https://github.com/jingyaogong/minimind", "commit": None},
    "upstream_dir": None,
    "data": {"source": None, "description": "无数据集，输入为测试文件 input.txt。"},
    "hyperparameters": {"batch_size": 8},
}


def write_config(root: Path, config: dict, name: str = "exp.json") -> Path:
    path = root / name
    path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    return path


class ValidateConfigTest(unittest.TestCase):
    def test_good_config_passes(self):
        self.assertEqual(rex.validate_config(GOOD_CONFIG, "good.json"), [])

    def test_template_passes_structure_but_not_strict(self):
        self.assertEqual(
            rex.validate_config(rex.TEMPLATE_CONFIG, "tpl.json", template=True), [])
        problems = rex.validate_config(rex.TEMPLATE_CONFIG, "tpl.json")
        self.assertTrue(any("占位符" in p for p in problems), problems)

    def test_missing_required_field_blocked(self):
        config = {k: v for k, v in GOOD_CONFIG.items() if k != "seed"}
        problems = rex.validate_config(config, "bad.json")
        self.assertTrue(any("缺必填字段 'seed'" in p for p in problems), problems)

    def test_unknown_field_blocked(self):
        config = dict(GOOD_CONFIG, sedd=42)
        problems = rex.validate_config(config, "bad.json")
        self.assertTrue(any("未知字段 'sedd'" in p for p in problems), problems)

    def test_command_string_blocked(self):
        config = dict(GOOD_CONFIG, command="python3 train.py")
        problems = rex.validate_config(config, "bad.json")
        self.assertTrue(any("argv" in p for p in problems), problems)

    def test_seed_null_without_note_blocked(self):
        config = copy.deepcopy(GOOD_CONFIG)
        config["seed"] = None
        config.pop("seed_note")
        config["command"] = ["python3", "-c", "pass"]
        problems = rex.validate_config(config, "bad.json")
        self.assertTrue(any("seed_note" in p for p in problems), problems)

    def test_seed_above_pythonhashseed_max_blocked(self):
        # cmd_run 把 seed 原样写入 PYTHONHASHSEED，其上限是
        # 4294967295；旧校验只查非负，seed=4294967296 校验通过，
        # run 时子进程 Python 启动期 fatal 退出、manifest 记 failed。
        config = dict(GOOD_CONFIG, seed=4294967296)
        problems = rex.validate_config(config, "bad.json")
        self.assertTrue(any("PYTHONHASHSEED" in p for p in problems), problems)
        # 上限本身合法，不得误拦。
        config = dict(GOOD_CONFIG, seed=4294967295)
        self.assertEqual(rex.validate_config(config, "good.json"), [])

    def test_seed_token_with_null_seed_blocked(self):
        config = dict(GOOD_CONFIG, seed=None, seed_note="无随机性。")
        problems = rex.validate_config(config, "bad.json")
        self.assertTrue(any("{seed}" in p for p in problems), problems)

    def test_unknown_token_blocked(self):
        config = copy.deepcopy(GOOD_CONFIG)
        config["command"] = ["python3", "train.py", "{epochs}"]
        problems = rex.validate_config(config, "bad.json")
        self.assertTrue(any("未知替换 token" in p for p in problems), problems)

    def test_unknown_token_variants_blocked(self):
        # 已知 token 的笔误变体（带数字/大写/连字符）不得逃过校验
        # 原样传给命令；旧正则只认 [a-z_] 时三者全部静默放行。
        for variant in ("{seed1}", "{Seed}", "{output-dir}"):
            config = copy.deepcopy(GOOD_CONFIG)
            config["command"] = ["python3", "train.py", variant]
            problems = rex.validate_config(config, "bad.json")
            self.assertTrue(
                any("未知替换 token" in p for p in problems),
                (variant, problems))

    def test_non_finite_numbers_blocked(self):
        # Python json 默认接受 NaN/Infinity/-Infinity（非标准 JSON），
        # 且 1e999 这类溢出字面量解析为 inf：NaN 的 timeout 比较恒假、
        # Infinity 等于静默取消超时，超参数 NaN 还会让 manifest 写出
        # 非法 JSON。非有限数无论出现在哪一层都须拦截。
        for bad in (math.nan, math.inf, -math.inf):
            config = dict(GOOD_CONFIG, timeout_seconds=bad)
            problems = rex.validate_config(config, "bad.json")
            self.assertTrue(any("非有限" in p for p in problems), (bad, problems))
        config = copy.deepcopy(GOOD_CONFIG)
        config["hyperparameters"] = {"lr": math.nan}
        problems = rex.validate_config(config, "bad.json")
        self.assertTrue(any("非有限" in p for p in problems), problems)
        config = dict(GOOD_CONFIG, timeout_seconds=60.5)
        self.assertEqual(rex.validate_config(config, "ok.json"), [])

    def test_bad_upstream_commit_blocked_null_allowed(self):
        config = copy.deepcopy(GOOD_CONFIG)
        config["upstream"]["commit"] = "not-a-sha!"
        problems = rex.validate_config(config, "bad.json")
        self.assertTrue(any("upstream.commit" in p for p in problems), problems)
        config["upstream"]["commit"] = None  # 未知标 null，不编造
        self.assertEqual(rex.validate_config(config, "ok.json"), [])

    def test_placeholder_in_purpose_blocked(self):
        config = dict(GOOD_CONFIG, purpose="<待填写的问题>")
        problems = rex.validate_config(config, "bad.json")
        self.assertTrue(any("占位符" in p for p in problems), problems)

    def test_placeholder_in_dict_key_blocked(self):
        # init 模板的 hyperparameters 占位在键名（"<参数名>"）：只把值填实、
        # 忘了改键名时也须拦截，嵌套对象同理；模板模式仍允许占位。
        config = copy.deepcopy(GOOD_CONFIG)
        config["hyperparameters"] = {"<参数名>": 0.001}
        problems = rex.validate_config(config, "bad.json")
        self.assertTrue(any("占位符" in p for p in problems), problems)
        config["hyperparameters"] = {"optimizer": {"TODO_lr": 0.001}}
        problems = rex.validate_config(config, "bad.json")
        self.assertTrue(any("占位符" in p for p in problems), problems)
        self.assertEqual(
            rex.validate_config(rex.TEMPLATE_CONFIG, "tpl.json", template=True), [])


class RunExperimentTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "input.txt").write_text("hello\n", encoding="utf-8")
        self.config_path = write_config(self.root, GOOD_CONFIG)

    def tearDown(self):
        self.tmp.cleanup()

    def _main(self, argv):
        with redirect_stdout(io.StringIO()):
            return rex.main(argv)

    def test_dry_run_does_not_execute_or_write(self):
        out_dir = self.root / "runs" / "dry"
        code = self._main(["dry-run", "--config", str(self.config_path),
                           "--output-dir", str(out_dir)])
        self.assertEqual(code, 0)
        self.assertFalse(out_dir.exists())

    def test_dry_run_missing_input_blocked(self):
        (self.root / "input.txt").unlink()
        code = self._main(["dry-run", "--config", str(self.config_path),
                           "--output-dir", str(self.root / "runs" / "dry")])
        self.assertEqual(code, 2)

    def test_run_produces_manifest_record_and_hashes(self):
        out_dir = self.root / "runs" / "r1"
        code = self._main(["run", "--config", str(self.config_path),
                           "--output-dir", str(out_dir)])
        self.assertEqual(code, 0)
        self.assertEqual((out_dir / "out.txt").read_text(encoding="utf-8"), "42")
        manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["status"], "success")
        self.assertEqual(manifest["exit_code"], 0)
        self.assertTrue(manifest["environment"]["python_version"])
        # 未安装的包记 null，不编造版本；上游 commit 未知记 null
        self.assertIsNone(
            manifest["environment"]["packages"]["definitely-not-installed-pkg-xyz"])
        self.assertIsNone(manifest["config"]["upstream"]["commit"])
        expected = hashlib.sha256(b"hello\n").hexdigest()
        self.assertEqual(manifest["inputs"][0]["sha256"], expected)
        self.assertTrue(manifest["outputs"][0]["exists"])
        record = (out_dir / "record.md").read_text(encoding="utf-8")
        self.assertIn("experiment-record-draft", record)
        for section in cr.REQUIRED_SECTIONS:
            self.assertIn(f"## {section}", record)
        self.assertIn("待补", record)          # 未知项如实标注
        self.assertIn("<待填写", record)       # 结论占位，改严格标记会被拦截

    def test_run_refuses_nonempty_output_dir(self):
        out_dir = self.root / "runs" / "r1"
        self.assertEqual(self._main(["run", "--config", str(self.config_path),
                                     "--output-dir", str(out_dir)]), 0)
        self.assertEqual(self._main(["run", "--config", str(self.config_path),
                                     "--output-dir", str(out_dir)]), 2)

    def test_run_refuses_output_dir_that_is_a_file(self):
        blocker = self.root / "runs" / "blocker"
        blocker.parent.mkdir(parents=True)
        blocker.write_text("not a directory", encoding="utf-8")
        self.assertEqual(self._main(["run", "--config", str(self.config_path),
                                     "--output-dir", str(blocker)]), 2)
        self.assertEqual(blocker.read_text(encoding="utf-8"), "not a directory")

    def test_failed_command_propagates_exit_code_and_manifest(self):
        config = copy.deepcopy(GOOD_CONFIG)
        config["command"] = ["python3", "-c", "raise SystemExit(7)"]
        config["outputs"] = []
        path = write_config(self.root, config, "fail.json")
        out_dir = self.root / "runs" / "fail"
        code = self._main(["run", "--config", str(path), "--output-dir", str(out_dir)])
        self.assertEqual(code, 7)
        manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["status"], "failed")

    def test_missing_declared_output_returns_3(self):
        config = copy.deepcopy(GOOD_CONFIG)
        config["command"] = ["python3", "-c", "pass"]
        path = write_config(self.root, config, "missing.json")
        out_dir = self.root / "runs" / "missing"
        code = self._main(["run", "--config", str(path), "--output-dir", str(out_dir)])
        self.assertEqual(code, 3)
        manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["status"], "missing_outputs")
        self.assertFalse(manifest["outputs"][0]["exists"])

    def test_compare_identical_known_fields_passes_unknown_blocks(self):
        out_dir = self.root / "runs" / "r1"
        self._main(["run", "--config", str(self.config_path),
                    "--output-dir", str(out_dir)])
        manifest_path = str(out_dir / "manifest.json")
        # upstream commit 为 null（未知）：不能宣称全部一致
        self.assertEqual(self._main(["compare", manifest_path, manifest_path]), 1)
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        manifest["config"]["upstream"]["commit"] = "0123456"
        known = self.root / "manifest-known.json"
        known.write_text(json.dumps(manifest), encoding="utf-8")
        self.assertEqual(self._main(["compare", str(known), str(known)]), 0)
        manifest["config"]["seed"] = 43
        different = self.root / "manifest-diff.json"
        different.write_text(json.dumps(manifest), encoding="utf-8")
        self.assertEqual(self._main(["compare", str(known), str(different)]), 1)

    def test_compare_normalizes_output_dir_paths(self):
        # 两次运行仅 runs 目录时间戳不同（command 与输出路径嵌绝对路径），
        # 产物哈希相同：不应误报 command/output_hashes 不同。
        manifests = []
        for stamp in ("20261220-022700", "20261220-022704"):
            out_dir = self.root / "runs" / f"exp-{stamp}"
            self._main(["run", "--config", str(self.config_path),
                        "--output-dir", str(out_dir)])
            manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            manifest["config"]["upstream"]["commit"] = "0123456"
            path = self.root / f"manifest-{stamp}.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            manifests.append((path, manifest))
        self.assertEqual(
            self._main(["compare", str(manifests[0][0]), str(manifests[1][0])]), 0)
        # 哈希真的不同时仍须判不同，规范化不能抹掉真实差异
        tampered = copy.deepcopy(manifests[1][1])
        tampered["outputs"][0]["sha256"] = "0" * 64
        tampered_path = self.root / "manifest-tampered.json"
        tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
        self.assertEqual(
            self._main(["compare", str(manifests[0][0]), str(tampered_path)]), 1)

    def test_compare_directory_inputs_and_outputs(self):
        # 目录型输入/产物（权重目录等）须有聚合哈希：两次内容相同判一致，
        # 任一文件变化判不同；旧版清单目录条目无聚合 sha256 时按逐文件
        # 清单现算，仍可对照。修复前目录哈希为 None，相同清单也判未知。
        data_dir = self.root / "data"
        (data_dir / "sub").mkdir(parents=True)
        (data_dir / "a.txt").write_text("a\n", encoding="utf-8")
        (data_dir / "sub" / "b.txt").write_text("b\n", encoding="utf-8")
        config = copy.deepcopy(GOOD_CONFIG)
        config["command"] = [
            "python3", "-c",
            "import pathlib, sys; d = pathlib.Path(sys.argv[1]);"
            " d.mkdir(parents=True); (d / 'w.bin').write_bytes(b'weights')",
            "{output_dir}/ckpt"]
        config["inputs"] = ["data"]
        config["outputs"] = ["{output_dir}/ckpt"]
        config_path = write_config(self.root, config, "dir-exp.json")
        manifests = []
        for stamp in ("r1", "r2"):
            out_dir = self.root / "runs" / stamp
            self.assertEqual(self._main(
                ["run", "--config", str(config_path),
                 "--output-dir", str(out_dir)]), 0)
            manifest = json.loads(
                (out_dir / "manifest.json").read_text(encoding="utf-8"))
            manifest["config"]["upstream"]["commit"] = "0123456"
            for entry in manifest["inputs"] + manifest["outputs"]:
                self.assertEqual(entry["type"], "directory")
                self.assertTrue(entry["sha256"], entry)
            path = self.root / f"manifest-dir-{stamp}.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            manifests.append((path, manifest))
        self.assertEqual(self._main(
            ["compare", str(manifests[0][0]), str(manifests[1][0])]), 0)
        # 旧版清单：删掉目录聚合 sha256，只剩逐文件清单，仍应判一致
        legacy = copy.deepcopy(manifests[1][1])
        for entry in legacy["inputs"] + legacy["outputs"]:
            entry.pop("sha256")
        legacy_path = self.root / "manifest-dir-legacy.json"
        legacy_path.write_text(json.dumps(legacy), encoding="utf-8")
        self.assertEqual(self._main(
            ["compare", str(manifests[0][0]), str(legacy_path)]), 0)
        # 目录里一个文件哈希变化：聚合值随之变化，判不同
        tampered = copy.deepcopy(legacy)
        tampered["outputs"][0]["files"][0]["sha256"] = "0" * 64
        tampered_path = self.root / "manifest-dir-tampered.json"
        tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
        self.assertEqual(self._main(
            ["compare", str(manifests[0][0]), str(tampered_path)]), 1)
        # 空目录是确定的空聚合哈希，不算未知
        empty = self.root / "empty"
        empty.mkdir()
        self.assertTrue(rex.describe_path(empty, "empty")["sha256"])
        # 清单结构坏了按未知/报错处理，不崩溃、不冒充一致
        broken = copy.deepcopy(legacy)
        broken["outputs"][0]["files"] = [{"path": "w.bin"}]
        broken_path = self.root / "manifest-dir-broken.json"
        broken_path.write_text(json.dumps(broken), encoding="utf-8")
        self.assertEqual(self._main(
            ["compare", str(manifests[0][0]), str(broken_path)]), 1)
        not_object = self.root / "manifest-list.json"
        not_object.write_text("[]", encoding="utf-8")
        self.assertEqual(self._main(
            ["compare", str(manifests[0][0]), str(not_object)]), 2)

    def test_compare_unknown_hashes_never_pass(self):
        # 两侧条目同为缺失/结构坏（哈希 None=未知）也不能判一致：
        # 否则两次都缺产物会被宣称「全部一致且无未知」。
        base = {
            "config": {"seed": 42, "hyperparameters": {},
                       "upstream": {"commit": "0123456"}},
            "environment": {"python_version": "3.12", "platform": "x",
                            "packages": {},
                            "upstream_captured": {"commit": None}},
            "plan": {"command": ["python3"], "output_dir": "/tmp/r1",
                     "cwd": "/tmp"},
            "inputs": [{"path": "data.txt", "exists": False}],
            "outputs": [{"path": "out.bin", "exists": False}],
            "exit_code": 0,
        }
        missing = self.root / "manifest-missing.json"
        missing.write_text(json.dumps(base), encoding="utf-8")
        self.assertEqual(
            self._main(["compare", str(missing), str(missing)]), 1)
        broken = copy.deepcopy(base)
        broken["inputs"] = [{"path": "data", "exists": True,
                             "type": "directory",
                             "files": [{"path": "w.bin"}]}]
        broken["outputs"] = [{"path": "out.bin", "exists": True,
                              "type": "file", "size": 3,
                              "sha256": "a" * 64}]
        broken_path = self.root / "manifest-broken-hash.json"
        broken_path.write_text(json.dumps(broken), encoding="utf-8")
        self.assertEqual(
            self._main(["compare", str(broken_path), str(broken_path)]), 1)
        # 一侧未知、一侧有真实哈希：同样不能判一致
        known = copy.deepcopy(broken)
        known["inputs"] = [{"path": "data", "exists": True, "type": "file",
                            "size": 3, "sha256": "b" * 64}]
        known_path = self.root / "manifest-known-hash.json"
        known_path.write_text(json.dumps(known), encoding="utf-8")
        self.assertEqual(
            self._main(["compare", str(broken_path), str(known_path)]), 1)
        self.assertEqual(
            self._main(["compare", str(known_path), str(known_path)]), 0)

    def test_init_writes_template_and_refuses_overwrite(self):
        output = self.root / "configs" / "new-exp.json"
        self.assertEqual(self._main(["init", "--output", str(output),
                                     "--name", "new-exp"]), 0)
        data = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(data["name"], "new-exp")
        self.assertEqual(rex.validate_config(data, "new.json", template=True), [])
        self.assertNotEqual(rex.validate_config(data, "new.json"), [])
        self.assertEqual(self._main(["init", "--output", str(output)]), 2)


class CheckRecordsConfigsTest(unittest.TestCase):
    def _make_repo(self, root: Path) -> None:
        (root / "docs").mkdir(parents=True)
        (root / "templates").mkdir()
        (root / "configs").mkdir()
        (root / "scripts").mkdir()
        (root / "README.md").write_text("# 仓库\n\n[索引](docs/索引与结论汇总.md)\n",
                                        encoding="utf-8")
        (root / "docs" / "索引与结论汇总.md").write_text("# 索引\n\n- [规范](规范.md)\n",
                                                         encoding="utf-8")
        (root / "docs" / "规范.md").write_text("# 规范\n", encoding="utf-8")
        template = "<!-- experiment-record-template: v1 -->\n# 模板\n\n" + "\n\n".join(
            f"## {name}\n\n<填写>" for name in cr.REQUIRED_SECTIONS)
        (root / "templates" / "实验记录模板.md").write_text(template, encoding="utf-8")
        (root / "templates" / "experiment-config.json").write_text(
            json.dumps(rex.TEMPLATE_CONFIG, ensure_ascii=False), encoding="utf-8")
        (root / "scripts" / "ok.py").write_text("print('ok')\n", encoding="utf-8")

    def test_good_config_and_template_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_repo(root)
            write_config(root / "configs", GOOD_CONFIG, "smoke.json")
            problems, stats = cr.check_all(root)
            self.assertEqual(problems, [])
            self.assertEqual(stats["configs"], 1)
            self.assertEqual(stats["scripts"], 1)

    def test_placeholder_config_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_repo(root)
            (root / "configs" / "tpl.json").write_text(
                json.dumps(rex.TEMPLATE_CONFIG, ensure_ascii=False), encoding="utf-8")
            problems, _ = cr.check_all(root)
            self.assertTrue(any("占位符" in p for p in problems), problems)

    def test_broken_script_and_bad_json_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_repo(root)
            (root / "scripts" / "bad.py").write_text("def broken(:\n", encoding="utf-8")
            (root / "configs" / "bad.json").write_text("{not json", encoding="utf-8")
            problems, _ = cr.check_all(root)
            self.assertTrue(any("语法错误" in p for p in problems), problems)
            self.assertTrue(any("不是合法 JSON" in p for p in problems), problems)


class LoadConfigNonUtf8Test(unittest.TestCase):
    def test_config_path_is_directory_reported_not_crash(self):
        # --config 指向目录时 read_text 抛 IsADirectoryError（OSError）：
        # 旧代码只捕获 FileNotFoundError，会抛 traceback 且退出码为 1；
        # 应与不存在/非 UTF-8 一样报校验失败（退出码 2）。
        with tempfile.TemporaryDirectory() as tmp:
            data, problems = rex.load_config(Path(tmp))
            self.assertIsNone(data)
            self.assertTrue(any("无法读取" in p for p in problems), problems)
            with redirect_stdout(io.StringIO()):
                self.assertEqual(
                    rex.main(["validate", "--config", tmp]), 2)

    def test_non_utf8_config_reported_not_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_bytes(b'{"name": "\xff"}')
            data, problems = rex.load_config(path)
            self.assertIsNone(data)
            self.assertTrue(any("UTF-8" in p for p in problems), problems)


class DuplicateJsonKeyTest(unittest.TestCase):
    """JSON 重复键：json 默认静默以后值覆盖前值，seed 写两遍时
    前一份意图无声消失、校验却放行，须在解析层拦截（任意层级）。"""

    def _config_text(self, old: str, new: str) -> str:
        text = json.dumps(GOOD_CONFIG, ensure_ascii=False)
        self.assertIn(old, text)
        return text.replace(old, new, 1)

    def test_duplicate_top_level_seed_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dup.json"
            path.write_text(
                self._config_text('"seed": 42', '"seed": 42, "seed": 43'),
                encoding="utf-8")
            data, problems = rex.load_config(path)
            self.assertIsNone(data)
            self.assertTrue(
                any("重复键" in p and "'seed'" in p for p in problems),
                problems)
            with redirect_stdout(io.StringIO()):
                self.assertEqual(
                    rex.main(["validate", "--config", str(path)]), 2)

    def test_duplicate_nested_hyperparameter_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dup.json"
            path.write_text(
                self._config_text(
                    '"batch_size": 8', '"batch_size": 8, "batch_size": 16'),
                encoding="utf-8")
            data, problems = rex.load_config(path)
            self.assertIsNone(data)
            self.assertTrue(
                any("重复键" in p and "'batch_size'" in p for p in problems),
                problems)

    def test_duplicate_key_manifest_compare_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            path.write_text('{"exit_code": 0, "exit_code": 1}',
                            encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                self.assertEqual(
                    rex.main(["compare", str(path), str(path)]), 2)


if __name__ == "__main__":
    unittest.main()
