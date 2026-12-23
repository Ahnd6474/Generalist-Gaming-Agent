import hashlib
import json
import stat
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kaggle"))
import playwright_offline as offline


class PlaywrightOfflineTest(unittest.TestCase):
    def browser_fixture(self, root):
        archive = root / "original.zip"
        entries = {
            "shell/chrome": b"ELF executable",
            "shell/resources.pak": b"resources",
        }
        with zipfile.ZipFile(archive, "w") as z:
            for name, value in entries.items():
                z.writestr(name, value)
        return {
            "kind": "browser",
            "name": "fixture-browser",
            "filename": archive.name,
            "executable": "shell/chrome",
            "install_dir": "chromium-fixture",
            "size": archive.stat().st_size,
            "sha256": offline.sha(archive),
            "expanded_files": {
                name: {
                    "size": len(value),
                    "sha256": hashlib.sha256(value).hexdigest(),
                    "mode": 0o755 if name.endswith("chrome") else 0o644,
                }
                for name, value in entries.items()
            },
        }, entries

    def test_archive_and_recursively_expanded_layouts_have_identical_staged_contents(
        self,
    ):
        root = self.folder()
        item, entries = self.browser_fixture(root)
        raw = offline.browser_source(root, item)
        self.assertEqual(raw["kind"], "archive")
        for layout in ["direct", "archive-wrapper", "flat"]:
            with self.subTest(layout=layout):
                data = root / layout
                data.mkdir()
                for name, value in entries.items():
                    relative = name
                    if layout == "archive-wrapper":
                        relative = "archive-folder/" + name
                    if layout == "flat":
                        relative = name.split("/", 1)[1]
                    path = data / relative
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(value)
                source = offline.browser_source(data, item)
                self.assertEqual(source["kind"], "expanded")
                destination = root / ("staged-" + layout)
                offline.stage_browser(source, item, destination)
                offline.stage_browser(source, item, destination)
                for name, value in entries.items():
                    self.assertEqual((destination / name).read_bytes(), value)
                self.assertFalse((data / "gga-extraction.json").exists())

    def test_expanded_browser_corruption_and_incomplete_resources_are_rejected(self):
        root = self.folder()
        item, entries = self.browser_fixture(root)
        data = root / "unpacked"
        for name, value in entries.items():
            path = data / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(value)
        (data / "shell/chrome").write_bytes(b"BAD executable")
        with self.assertRaisesRegex(FileNotFoundError, "SHA256 differs"):
            offline.browser_source(data, item)
        (data / "shell/chrome").write_bytes(entries["shell/chrome"])
        incomplete = root / "incomplete-resources"
        (incomplete / "shell").mkdir(parents=True)
        (incomplete / "shell/chrome").write_bytes(entries["shell/chrome"])
        with self.assertRaisesRegex(FileNotFoundError, "resources.pak"):
            offline.browser_source(incomplete, item)

    def test_corrupt_archive_is_not_silently_replaced_by_expanded_fallback(self):
        root = self.folder()
        item, entries = self.browser_fixture(root)
        for name, value in entries.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(value)
        archive = root / item["filename"]
        archive.write_bytes(b"x" * item["size"])
        with self.assertRaisesRegex(ValueError, "SHA256 differs"):
            offline.browser_source(root, item)

    def test_expanded_member_cannot_escape_input_root(self):
        root = self.folder()
        item, _ = self.browser_fixture(root)
        item["expanded_files"] = {"../escape": {"size": 0, "sha256": "", "mode": 0o755}}
        with self.assertRaisesRegex(ValueError, "unsafe browser member"):
            offline.verify_expanded_tree(root, item)

    def folder(self):
        tmp = tempfile.TemporaryDirectory(dir=ROOT / ".tools")
        self.addCleanup(tmp.cleanup)
        return Path(tmp.name)

    def test_extraction_preserves_contents_and_reuses_only_matching_complete_cache(
        self,
    ):
        root = self.folder()
        archive = root / "browser.zip"
        with zipfile.ZipFile(archive, "w") as z:
            entry = zipfile.ZipInfo("shell/chrome")
            entry.external_attr = (stat.S_IFREG | 0o755) << 16
            z.writestr(entry, b"ELF fixture")
        dest = root / "browser"
        self.assertEqual(offline.extract_archive(archive, dest), dest)
        self.assertEqual((dest / "shell/chrome").read_bytes(), b"ELF fixture")
        self.assertEqual(offline.extract_archive(archive, dest), dest)
        incomplete = root / "incomplete"
        incomplete.mkdir()
        with self.assertRaises(FileExistsError):
            offline.extract_archive(archive, incomplete)

    def test_unsafe_paths_and_symlinks_rejected_before_writing(self):
        root = self.folder()
        for i, name in enumerate(
            ["../escape", "/absolute", "C:/outside", "bad\\path", "link"]
        ):
            archive = root / f"bad-{i}.zip"
            with zipfile.ZipFile(archive, "w") as z:
                entry = zipfile.ZipInfo(name)
                entry.filename = name
                if name == "link":
                    entry.external_attr = (stat.S_IFLNK | 0o777) << 16
                z.writestr(entry, b"outside")
            destination = root / f"out-{i}"
            with self.assertRaises(ValueError):
                offline.extract_archive(archive, destination)
            self.assertFalse(destination.exists())
        self.assertFalse((root.parent / "escape").exists())

    def test_input_integrity_rejects_modified_bytes(self):
        root = self.folder()
        path = root / "package.whl"
        path.write_bytes(b"correct")
        spec = {
            "files": [
                {
                    "filename": path.name,
                    "size": 7,
                    "sha256": hashlib.sha256(b"correct").hexdigest(),
                }
            ]
        }
        offline.verify_files(root, spec)
        path.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            offline.verify_files(root, spec)

    def test_unpacked_input_preferred_when_original_zip_is_also_present(self):
        root = self.folder()
        (root / "playwright-offline-manifest.json").write_text("{}")
        (root / "playwright-offline.zip").write_bytes(b"retained original")
        self.assertEqual(offline.locate_bundle(root, root / "work"), root.resolve())

    def test_prepared_real_assets_match_pinned_manifest(self):
        root = ROOT / ".tools/kaggle-playwright-offline"
        if not (root / "playwright-offline.zip").exists():
            self.skipTest("prepare offline assets first")
        spec = json.loads((ROOT / "config/kaggle_playwright_offline.json").read_text())
        offline.verify_files(root, spec)
        with zipfile.ZipFile(root / "playwright-offline.zip") as z:
            self.assertIsNone(z.testzip())
            self.assertEqual(
                set(z.namelist()),
                {"playwright-offline-manifest.json"}
                | {i["filename"] for i in spec["files"]},
            )


if __name__ == "__main__":
    unittest.main()
