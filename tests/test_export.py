"""scripts/export_run.py (R2 export, manifest, read-back through the accelerator) and the trainer's event log."""
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.export_run import build_manifest, export_r2, plan_files, r2_settings, verify_through_tsa  # noqa: E402
from train.train_lora import latest_complete_checkpoint, log_event  # noqa: E402


class FakeS3:
    def __init__(self, truncate: str | None = None):
        self.objects, self.truncate = {}, truncate

    def upload_file(self, path, bucket, key):
        data = Path(path).read_bytes()
        self.objects[(bucket, key)] = data[:-1] if self.truncate and key.endswith(self.truncate) else data

    def put_object(self, Bucket, Key, Body, **_):
        self.objects[(Bucket, Key)] = Body

    def head_object(self, Bucket, Key):
        return {"ContentLength": len(self.objects[(Bucket, Key)])}


def make_run(root: Path, merged: bool = True) -> tuple[Path, Path]:
    run, out = root / "runs" / "r1", root / "outputs" / "r1"
    (run / "adapter").mkdir(parents=True)
    (run / "adapter" / "adapter_model.safetensors").write_bytes(b"A" * 1000)
    (run / "adapter" / "adapter_config.json").write_text("{}")
    (run / "checkpoints" / "checkpoint-250").mkdir(parents=True)
    (run / "checkpoints" / "checkpoint-250" / "optimizer.pt").write_bytes(b"O" * 50)
    if merged:
        (run / "merged").mkdir()
        (run / "merged" / "model.safetensors").write_bytes(b"M" * 5000)
        (run / "merged" / "config.json").write_text('{"m": 1}')
    (run / "run.json").write_text('{"settings": {}}')
    (run / "events.jsonl").write_text('{"event": "pod_start"}\n')
    out.mkdir(parents=True)
    (out / "temperatures.json").write_text('{"temperatures": {}}')
    (out / "dev").mkdir()
    (out / "dev" / "results.jsonl").write_text("{}\n")
    return run, out


class ExportTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_plan_takes_weights_and_records_but_not_checkpoints_or_raw_results(self):
        run, out = make_run(self.root)
        keys = [k for _, k in plan_files(run, out)]
        self.assertEqual(keys, ["adapter/adapter_config.json", "adapter/adapter_model.safetensors", "merged/config.json",
                                "merged/model.safetensors", "run.json", "events.jsonl", "eval/temperatures.json"])

    def test_plan_without_merged_is_adapter_only_and_without_adapter_fails(self):
        run, _ = make_run(self.root, merged=False)
        self.assertFalse(any(k.startswith("merged/") for _, k in plan_files(run)))
        (run / "adapter" / "adapter_model.safetensors").unlink()
        with self.assertRaises(FileNotFoundError):
            plan_files(run)

    def test_export_r2_uploads_under_prefix_with_manifest(self):
        run, out = make_run(self.root)
        plan = plan_files(run, out)
        manifest = build_manifest(plan, "r1")
        s3 = FakeS3()
        result = export_r2(s3, "bkt", "/jasmine/r1/", plan, manifest)
        self.assertEqual(result["uri"], "s3://bkt/jasmine/r1/")
        self.assertEqual(result["files"], len(plan) + 1)
        self.assertEqual(s3.objects[("bkt", "jasmine/r1/merged/model.safetensors")], b"M" * 5000)
        stored = json.loads(s3.objects[("bkt", "jasmine/r1/manifest.json")])
        by_key = {f["key"]: f for f in stored["files"]}
        self.assertEqual(by_key["adapter/adapter_model.safetensors"]["sha256"], hashlib.sha256(b"A" * 1000).hexdigest())
        self.assertEqual(stored["total_bytes"], sum(p.stat().st_size for p, _ in plan))

    def test_export_r2_fails_when_an_object_is_short(self):
        run, out = make_run(self.root)
        plan = plan_files(run, out)
        with self.assertRaises(RuntimeError):
            export_r2(FakeS3(truncate="model.safetensors"), "bkt", "p", plan, build_manifest(plan, "r1"))

    def test_readback_through_tsa_checks_sha_on_cold_and_warm_pass(self):
        run, out = make_run(self.root)
        plan = plan_files(run, out)
        manifest = build_manifest(plan, "r1")
        blobs = {f"http://tsa/r2/bkt/jasmine/r1/{k}": p.read_bytes() for p, k in plan}
        calls = []

        def opener(url, timeout=None):
            calls.append(url)
            return io.BytesIO(blobs[url])

        result = verify_through_tsa("http://tsa/r2/", "bkt", "jasmine/r1", manifest, opener=opener)
        self.assertEqual(len(calls), 2 * len(plan))
        self.assertEqual(result["bytes"], manifest["total_bytes"])
        blobs["http://tsa/r2/bkt/jasmine/r1/run.json"] = b"corrupted"
        with self.assertRaises(RuntimeError):
            verify_through_tsa("http://tsa/r2", "bkt", "jasmine/r1", manifest, opener=opener)

    def test_r2_settings_from_secret_dir_env_fallback_and_incomplete(self):
        d = self.root / "secret"
        d.mkdir()
        for k, v in {"R2_ENDPOINT": "https://x\n", "R2_BUCKET": "bkt", "AWS_ACCESS_KEY_ID": "id"}.items():
            (d / k).write_text(v)
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(r2_settings(d))
        with mock.patch.dict(os.environ, {"AWS_SECRET_ACCESS_KEY": "sk", "R2_PREFIX": "jasmine"}, clear=True):
            cfg = r2_settings(d)
        self.assertEqual((cfg["R2_ENDPOINT"], cfg["R2_BUCKET"], cfg["AWS_SECRET_ACCESS_KEY"], cfg["R2_PREFIX"]), ("https://x", "bkt", "sk", "jasmine"))


class ResumeTest(unittest.TestCase):
    def test_resume_skips_a_checkpoint_that_was_killed_mid_save(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for step, files in ((250, ("adapter_model.safetensors", "optimizer.pt", "trainer_state.json")),
                                (500, ("adapter_model.safetensors", "optimizer.pt", "trainer_state.json")),
                                (750, ("adapter_model.safetensors", "optimizer.pt")),   # no trainer_state.json: died mid-save
                                (1000, ())):                                              # empty directory
                d = root / f"checkpoint-{step}"
                d.mkdir()
                for name in files:
                    (d / name).write_bytes(b"x")
            ckpt, skipped = latest_complete_checkpoint(root)
            self.assertEqual((ckpt.name, skipped), ("checkpoint-500", ["checkpoint-1000", "checkpoint-750"]))
            self.assertEqual(latest_complete_checkpoint(root / "missing"), (None, []))
            (root / "checkpoint-250" / "trainer_state.json").unlink()
            (root / "checkpoint-500" / "adapter_model.safetensors").unlink()
            self.assertEqual(latest_complete_checkpoint(root)[0], None)


class EventLogTest(unittest.TestCase):
    def test_rank_zero_appends_json_lines_and_other_ranks_stay_silent(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"HOSTNAME": "pod-a", "NODE_NAME": "node-1", "RANK": "0"}):
                log_event(tmp, "train_begin", step=250)
                log_event(tmp, "checkpoint", step=500)
            with mock.patch.dict(os.environ, {"RANK": "3"}):
                log_event(tmp, "checkpoint", step=500)
            rows = [json.loads(l) for l in (Path(tmp) / "events.jsonl").read_text().splitlines()]
            self.assertEqual([(r["event"], r["step"], r["pod"], r["node"]) for r in rows],
                             [("train_begin", 250, "pod-a", "node-1"), ("checkpoint", 500, "pod-a", "node-1")])
            self.assertTrue(all(r["t"].endswith("Z") and isinstance(r["ts"], float) for r in rows))

    def test_unwritable_directory_does_not_raise(self):
        with mock.patch.dict(os.environ, {"RANK": "0"}):
            log_event("/nonexistent/dir/for/qdm", "step", step=1)


if __name__ == "__main__":
    unittest.main()
