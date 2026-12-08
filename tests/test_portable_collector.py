import hashlib
import http.server
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
(ROOT / '.tools').mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "scripts"))
import portable_collect as portable

BODY = bytes(range(256)) * 8192


class Handler(http.server.BaseHTTPRequestHandler):
    ranges = []

    def log_message(self, *args):
        pass

    def do_GET(self):
        value = self.headers.get("Range")
        self.ranges.append(value)
        start = int(value.split("=")[1].split("-")[0]) if value else 0
        self.send_response(206 if start else 200)
        if start:
            self.send_header("Content-Range", f"bytes {start}-{len(BODY)-1}/{len(BODY)}")
        self.send_header("Content-Length", str(len(BODY)-start))
        self.end_headers()
        self.wfile.write(BODY[start:])


def row(url):
    return dict(id=hashlib.sha256(url.encode()).hexdigest(), url=url, source="fixture",
                revision="0"*40, path="raw/fixture.bin", expected_size=len(BODY),
                expected_sha256=hashlib.sha256(BODY).hexdigest(), license="test",
                purpose="test", split="train", priority=1)


class PortableTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("GGA_PORTABLE_NETWORK_TEST") == "1", "Opt-in live public-source check")
    def test_executable_public_sources(self):
        exe = ROOT / "dist/GGA-Collector-Windows-x64/GGA-Collector.exe"
        rows = json.loads((ROOT / "config/collection.lock.json").read_text(encoding="utf-8"))["files"]
        selected = [min((r for r in rows if urlsplit(r["url"]).hostname == host), key=lambda r: r["expected_size"])
                    for host in ("codeload.github.com", "huggingface.co")]
        with tempfile.TemporaryDirectory(dir=ROOT / ".tools") as td:
            base = Path(td)
            lock = base / "lock.json"
            lock.write_text(json.dumps(dict(version=1, files=selected)))
            result = subprocess.run([str(exe), "start", "--root", str(base / "output"), "--manifest", str(lock), "--reserve-gb", "0"],
                                    capture_output=True, text=True, timeout=180)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            for r in selected:
                self.assertEqual(hashlib.sha256((base / "output/data" / r["path"]).read_bytes()).hexdigest(), r["expected_sha256"])

    def test_manifest_rejects_escape_and_credentials(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".tools") as td:
            path = Path(td) / "lock.json"
            for unsafe in ("raw/../escape", "raw/C:/escape", "raw/CON.txt", "raw/a\\b", "raw/a./b"):
                r = row("https://huggingface.co/file")
                r["path"] = unsafe
                path.write_text(json.dumps(dict(version=1, files=[r])))
                with self.subTest(unsafe=unsafe), self.assertRaises(ValueError):
                    portable.load_manifest(path)
            r = row("https://secret@huggingface.co/file")
            path.write_text(json.dumps(dict(version=1, files=[r])))
            with self.assertRaises(ValueError):
                portable.load_manifest(path)

    def test_import_preserves_checkpoint_and_rejects_changed_identity(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".tools") as td:
            portable.configure(td)
            r = row("https://huggingface.co/file")
            portable.import_manifest([r], "original")
            c = portable.collect.connect()
            c.execute("UPDATE files SET status='complete',bytes=123")
            c.commit(); c.close()
            portable.import_manifest([r], "original")
            c = portable.collect.connect()
            self.assertEqual(c.execute("SELECT bytes FROM files").fetchone()[0], 123)
            c.close()
            with self.assertRaises(ValueError):
                portable.import_manifest([r], "changed")

    def test_executable_resumes_without_python_on_path(self):
        exe = ROOT / "dist/GGA-Collector-Windows-x64/GGA-Collector.exe"
        if not exe.exists():
            self.skipTest("Build executable first")
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory(prefix="portable 한글 ", dir=ROOT / ".tools") as td:
                base = Path(td)
                r = row(f"http://127.0.0.1:{server.server_port}/fixture")
                lock = base / "collection.lock.json"
                lock.write_text(json.dumps(dict(version=1, files=[r])))
                output = base / "output"
                dest = output / "data/raw/fixture.bin"
                dest.parent.mkdir(parents=True)
                dest.with_suffix(".bin.part").write_bytes(BODY[:12345])
                env = dict(os.environ, PATH=str(Path(os.environ["SystemRoot"]) / "System32"))
                common = ["--root", str(output), "--manifest", str(lock), "--allow-localhost", "--reserve-gb", "0"]
                def call(command, *extra):
                    return subprocess.run([str(exe), command, *common, *extra], env=env, capture_output=True, text=True, timeout=90)
                result = call("start")
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(dest.read_bytes(), BODY)
                self.assertEqual(Handler.ranges[-1], "bytes=12345-")
                requests = len(Handler.ranges)
                self.assertEqual(call("start").returncode, 0)
                self.assertEqual(len(Handler.ranges), requests)
                self.assertEqual(call("stop").returncode, 0)
                self.assertEqual(call("start", "--automatic").returncode, 2)
                self.assertEqual(call("start").returncode, 0)
                dest.unlink()  # Recover missing completed file from existing DB.
                self.assertEqual(call("start").returncode, 0)
                self.assertEqual(dest.read_bytes(), BODY)
        finally:
            server.shutdown(); server.server_close()


if __name__ == "__main__":
    unittest.main()
