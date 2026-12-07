import hashlib
import http.server
import importlib.util
from pathlib import Path
import tempfile
import threading
import unittest
import shutil
import zipfile

spec = importlib.util.spec_from_file_location('collect', Path(__file__).resolve().parents[1] / 'scripts/collect.py')
collect = importlib.util.module_from_spec(spec)
spec.loader.exec_module(collect)
BODY = bytes(range(256)) * 8192


class Handler(http.server.BaseHTTPRequestHandler):
    seen = []

    def log_message(self, *args):
        pass

    def do_GET(self):
        header = self.headers.get('Range')
        self.seen.append(header)
        start = int(header.split('=')[1].split('-')[0]) if header else 0
        if self.path == '/ignore':
            start = 0
        if header and self.path != '/ignore':
            self.send_response(206)
            self.send_header('Content-Range', 'bytes %d-%d/%d' % (start + (1 if self.path == '/bad' else 0), len(BODY)-1, len(BODY)))
        else:
            self.send_response(200)
        self.send_header('Content-Length', str(len(BODY)-start))
        self.end_headers()
        try:
            self.wfile.write(BODY[start:])
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass


class ResumeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = 'http://127.0.0.1:%d' % cls.server.server_port

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def test_range_resume_and_completed_skip(self):
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / 'file.bin'
            dest.with_suffix('.bin.part').write_bytes(BODY[:12345])
            result = collect.download(self.base+'/range', dest, len(BODY), hashlib.sha256(BODY).hexdigest())
            self.assertEqual(dest.read_bytes(), BODY)
            self.assertEqual(Handler.seen[-1], 'bytes=12345-')
            n = len(Handler.seen)
            self.assertEqual(collect.download(self.base+'/range', dest, len(BODY), result[1]), result)
            self.assertEqual(len(Handler.seen), n)

    def test_ignored_range_restarts(self):
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / 'file.bin'
            dest.with_suffix('.bin.part').write_bytes(BODY[:123])
            collect.download(self.base+'/ignore', dest, len(BODY), hashlib.sha256(BODY).hexdigest())
            self.assertEqual(dest.read_bytes(), BODY)

    def test_bad_range_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / 'file.bin'
            part = dest.with_suffix('.bin.part')
            part.write_bytes(BODY[:123])
            with self.assertRaises(ValueError):
                collect.download(self.base+'/bad', dest, len(BODY))
            self.assertEqual(part.read_bytes(), BODY[:123])

    def test_corrupt_partial_quarantined(self):
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / 'file.bin'
            dest.with_suffix('.bin.part').write_bytes(b'x' * len(BODY))
            with self.assertRaises(ValueError):
                collect.download(self.base+'/range', dest, len(BODY), hashlib.sha256(BODY).hexdigest())
            self.assertFalse(dest.exists())
            self.assertTrue(dest.with_suffix('.bin.part.corrupt').exists())

    def test_crash_after_write_resumes(self):
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / 'file.bin'
            def crash(count):
                raise RuntimeError('Simulated crash before completion commit')
            with self.assertRaises(RuntimeError):
                collect.download(self.base+'/range', dest, len(BODY), callback=crash)
            self.assertFalse(dest.exists())
            self.assertTrue(dest.with_suffix('.bin.part').exists())
            collect.download(self.base+'/range', dest, len(BODY), hashlib.sha256(BODY).hexdigest())
            self.assertEqual(dest.read_bytes(), BODY)

    @unittest.skipUnless(shutil.which('curl.exe'), 'Windows curl required')
    def test_native_curl_resumes_and_handles_ignored_range(self):
        for endpoint in ['/range', '/ignore']:
            with self.subTest(endpoint=endpoint), tempfile.TemporaryDirectory() as td:
                part = Path(td) / 'data.part'
                part.write_bytes(BODY[:12345])
                collect.curl_fill(self.base + endpoint, part, None, None, len(BODY))
                self.assertEqual(part.read_bytes(), BODY)

    def test_completed_zip_partial_recovers_without_request(self):
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / 'archive.zip'
            part = dest.with_suffix('.zip.part')
            with zipfile.ZipFile(part, 'w') as z:
                z.writestr('README.md', 'test archive')
            expected = part.read_bytes()
            collect.download('https://codeload.github.com/not-a-real-source', dest)
            self.assertEqual(dest.read_bytes(), expected)


if __name__ == '__main__':
    unittest.main()
