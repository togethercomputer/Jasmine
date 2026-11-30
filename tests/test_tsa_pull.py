"""scripts/tsa_pull.py: snapshot through the accelerator into the HF cache layout, verified by content hash."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.tsa_pull import pull  # noqa: E402

COMMIT = "a" * 40
SMALL, BIG = b'{"model_type": "x"}', b"W" * 100_000


def git_sha1(data: bytes) -> str:
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def fake_hub(big: bytes = BIG):
    calls = []
    info = {"sha": COMMIT, "siblings": [
        {"rfilename": "config.json", "size": len(SMALL), "blobId": git_sha1(SMALL)},
        {"rfilename": "sub/model.safetensors", "size": len(BIG), "blobId": "ignored", "lfs": {"sha256": hashlib.sha256(BIG).hexdigest(), "size": len(BIG)}}]}

    def opener(url, timeout=None):
        calls.append(url)
        if "/api/models/org/m/revision/" in url:
            return io.BytesIO(json.dumps(info).encode())
        return io.BytesIO(SMALL if url.endswith("config.json") else big)
    return opener, calls


class TsaPullTest(unittest.TestCase):
    def test_pull_writes_cache_layout_and_verifies(self):
        with tempfile.TemporaryDirectory() as tmp:
            opener, calls = fake_hub()
            result = pull("org/m", "main", "http://tsa:18080/", Path(tmp), workers=2, opener=opener)
            snap = Path(tmp) / "models--org--m" / "snapshots" / COMMIT
            self.assertEqual((snap / "config.json").read_bytes(), SMALL)
            self.assertEqual((snap / "sub" / "model.safetensors").read_bytes(), BIG)
            self.assertEqual((Path(tmp) / "models--org--m" / "refs" / "main").read_text(), COMMIT)
            self.assertEqual((result["files"], result["bytes_fetched"]), (2, len(SMALL) + len(BIG)))
            self.assertIn("http://tsa:18080/org/m/resolve/" + COMMIT + "/sub/model.safetensors", calls)
            again = pull("org/m", "main", "http://tsa:18080", Path(tmp), opener=opener)  # verified files are not refetched
            self.assertEqual(again["bytes_fetched"], 0)

    def test_corrupt_bytes_are_rejected_and_not_left_in_the_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            opener, _ = fake_hub(big=b"X" * len(BIG))
            with self.assertRaises(RuntimeError):
                pull("org/m", COMMIT, "http://tsa:18080", Path(tmp), workers=1, opener=opener)
            snap = Path(tmp) / "models--org--m" / "snapshots" / COMMIT
            self.assertFalse((snap / "sub" / "model.safetensors").exists())
            self.assertFalse((snap / "sub" / "model.safetensors.part").exists())


if __name__ == "__main__":
    unittest.main()
