import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kaggle"))
import chromium_native as native
from playwright_offline import verify_file


class ChromiumNativeTest(unittest.TestCase):
    def folder(self):
        tmp = tempfile.TemporaryDirectory(dir=ROOT / ".tools")
        self.addCleanup(tmp.cleanup)
        return Path(tmp.name)

    def bundle(self, root):
        root.mkdir(parents=True, exist_ok=True)
        (root / "lib").mkdir()
        libs = {}
        for name in [
            "libatk-1.0.so.0",
            "libatk-bridge-2.0.so.0",
            "libatspi.so.0",
            "libXcomposite.so.1",
            "libXi.so.6",
            "libXfixes.so.3",
        ]:
            value = name.encode()
            (root / "lib" / name).write_bytes(value)
            libs[name] = {
                "path": "lib/" + name,
                "size": len(value),
                "sha256": hashlib.sha256(value).hexdigest(),
            }
        (root / "chromium-system-libs-manifest.json").write_text("{}")
        return {"libraries": libs, "source_distribution": "fixture"}

    def test_actual_missing_library_log_is_parsed(self):
        names = [
            "libatk-1.0.so.0",
            "libatk-bridge-2.0.so.0",
            "libXcomposite.so.1",
            "libatspi.so.0",
        ]
        output = "\n".join("\t" + name + " => not found" for name in names)
        self.assertEqual(native.parse_ldd(output), sorted(names))
        self.assertEqual(native.parse_ldd("not a dynamic executable", 1), [])

    def test_abi_version_error_is_not_treated_as_an_installable_missing_file(self):
        with self.assertRaisesRegex(RuntimeError, "ABI/version"):
            native.parse_ldd("chrome: libc.so.6: version `GLIBC_99.0' not found", 1)

    def test_existing_runtime_needs_no_bundle_or_environment_change(self):
        environment = {"LD_LIBRARY_PATH": "/cuda/lib", "EXISTING": "keep"}
        with patch.object(native, "ldd_missing", return_value=[]):
            result = native.ensure_native_libraries(
                "chrome", self.folder(), self.folder(), None, environment=environment
            )
        self.assertEqual(result, environment)

    def test_only_missing_libraries_and_transitive_dependencies_are_staged(self):
        root = self.folder()
        spec = self.bundle(root / "input")
        first = [
            "libatk-1.0.so.0",
            "libatk-bridge-2.0.so.0",
            "libXcomposite.so.1",
            "libatspi.so.0",
        ]
        original = dict(os.environ)
        work = root / "work"
        with patch.object(
            native, "ldd_missing", side_effect=[first, ["libXi.so.6"], []]
        ):
            result = native.ensure_native_libraries(
                "chrome",
                root / "input",
                work,
                spec,
                environment={"LD_LIBRARY_PATH": "/cuda/lib"},
            )
        self.assertEqual(
            {p.name for p in (work / "lib").iterdir()}, set(first) | {"libXi.so.6"}
        )
        self.assertTrue(result["LD_LIBRARY_PATH"].endswith(":/cuda/lib"))
        self.assertEqual(dict(os.environ), original)
        self.assertFalse(
            json.loads((work / "native-libraries.json").read_text())[
                "system_files_modified"
            ]
        )

    def test_corrupt_library_is_rejected_before_copy_or_environment_commit(self):
        root = self.folder()
        spec = self.bundle(root / "input")
        (root / "input/lib/libatspi.so.0").write_bytes(
            b"x" * spec["libraries"]["libatspi.so.0"]["size"]
        )
        original = dict(os.environ)
        with (
            patch.object(native, "ldd_missing", return_value=["libatspi.so.0"]),
            self.assertRaisesRegex(ValueError, "SHA256"),
        ):
            native.ensure_native_libraries(
                "chrome", root / "input", root / "work", spec
            )
        self.assertFalse((root / "work/lib/libatspi.so.0").exists())
        self.assertEqual(dict(os.environ), original)

    def test_uncovered_dependency_is_not_replaced_with_an_unrelated_library(self):
        root = self.folder()
        spec = self.bundle(root / "input")
        with (
            patch.object(native, "ldd_missing", return_value=["libcuda.so.1"]),
            self.assertRaisesRegex(RuntimeError, "does not cover"),
        ):
            native.ensure_native_libraries(
                "chrome", root / "input", root / "work", spec
            )
        self.assertFalse((root / "work/lib/libcuda.so.1").exists())

    def test_real_prepared_libraries_are_verified_linux_elf(self):
        folder = ROOT / ".tools/kaggle-chromium-system-libs/bundle"
        if not folder.exists():
            self.skipTest("prepare native bundle first")
        spec = json.loads(
            (ROOT / "config/kaggle_chromium_system_libs.json").read_text()
        )
        for record in spec["libraries"].values():
            path = folder / record["path"]
            verify_file(path, record)
            with path.open("rb") as f:
                header = f.read(20)
            self.assertEqual(header[:4], b"\x7fELF")
            self.assertEqual(int.from_bytes(header[18:20], "little"), 62)


if __name__ == "__main__":
    unittest.main()
