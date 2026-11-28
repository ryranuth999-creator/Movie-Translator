from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from services.local_media_server import LocalMediaServer, parse_byte_range


class LocalMediaServerTests(TestCase):
    def test_parse_byte_range_handles_standard_suffix_and_invalid_ranges(self):
        self.assertIsNone(parse_byte_range(None, 100))
        self.assertEqual(parse_byte_range("bytes=0-9", 100), (0, 9))
        self.assertEqual(parse_byte_range("bytes=50-", 100), (50, 99))
        self.assertEqual(parse_byte_range("bytes=-10", 100), (90, 99))
        self.assertEqual(parse_byte_range("bytes=0-999", 100), (0, 99))
        with self.assertRaises(ValueError):
            parse_byte_range("bytes=100-110", 100)
        with self.assertRaises(ValueError):
            parse_byte_range("bytes=20-10", 100)

    def test_streams_full_and_range_requests_and_busts_cache_on_change(self):
        with TemporaryDirectory() as tmp:
            sample = Path(tmp) / "movie.mp4"
            payload = bytes(range(256)) * 4
            sample.write_bytes(payload)

            try:
                server = LocalMediaServer()
            except OSError as exc:
                self.skipTest(f"Loopback port binding unavailable in sandbox: {exc}")
            self.addCleanup(server.close)

            url = server.register(sample)
            self.assertEqual(server.register(sample), url)

            with urlopen(url) as resp:
                self.assertEqual(resp.status, 200)
                self.assertEqual(resp.headers["Accept-Ranges"], "bytes")
                self.assertEqual(resp.headers["Content-Type"], "video/mp4")
                self.assertEqual(resp.read(), payload)

            req = Request(url, headers={"Range": "bytes=10-29"})
            with urlopen(req) as resp:
                self.assertEqual(resp.status, 206)
                self.assertEqual(resp.headers["Content-Range"], f"bytes 10-29/{len(payload)}")
                self.assertEqual(resp.read(), payload[10:30])

            head_req = Request(url, method="HEAD")
            with urlopen(head_req) as resp:
                self.assertEqual(resp.status, 200)
                self.assertEqual(resp.headers["Content-Length"], str(len(payload)))
                self.assertEqual(resp.read(), b"")

            bad_range = Request(url, headers={"Range": "bytes=9999-10000"})
            with self.assertRaises(HTTPError) as raised:
                urlopen(bad_range)
            self.assertEqual(raised.exception.code, 416)

            sample.write_bytes(payload + b"extra")
            new_url = server.register(sample)
            self.assertNotEqual(new_url, url)
