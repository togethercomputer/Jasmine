"""Launch the same recipe as a Together fine-tuning job (no GPUs of your own needed).

    python train/train_together.py --config configs/sft-qwen3.5-4b.json --data data/v1            # preview
    python train/train_together.py --config configs/sft-qwen3.5-4b.json --data data/v1 --launch   # billed

Uploads sft/train.jsonl and sft/dev.jsonl in Together's conversational format with
train_on_inputs=False (completion-only loss on the letter), waits for file processing, and
creates the job. This mirrors togethercomputer/tev1's examples/train_together.py; settings
keys are Together's fine-tuning API names. Requires `pip install -e .[together]` and TOGETHER_API_KEY.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SETTINGS = dict(
    model="Qwen/Qwen3.5-4B", suffix="qdm-4b-v0", training_method="sft", lora=True,
    lora_r=16, lora_alpha=32, lora_dropout=0, lora_trainable_modules="all-linear",
    n_epochs=2, batch_size=8, gradient_accumulation_steps=1, learning_rate=5e-5,
    lr_scheduler_type="cosine", scheduler_num_cycles=0.5, min_lr_ratio=0, max_grad_norm=1, weight_decay=0,
    warmup_ratio=0.03, max_seq_length=8192, packing=True, n_evals=8, n_checkpoints=4,
    early_stopping_enabled=False, random_seed=42, train_on_inputs=False,
)
LOCAL_ONLY = {"_comment", "revision", "bf16", "gradient_checkpointing"}


def _conversational(src: Path, dst: Path) -> int:
    n = 0
    with src.open() as f, dst.open("w") as g:
        for line in f:
            if line.strip():
                g.write(json.dumps({"messages": json.loads(line)["messages"]}, ensure_ascii=False) + "\n")
                n += 1
    return n


def upload_ready(client, path: Path, timeout=900) -> str:
    uploaded = client.files.upload(file=str(path), purpose="fine-tune", check=True)
    print(f"uploaded {path.name}: {uploaded.id}", flush=True)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = getattr(client.files.retrieve(uploaded.id), "processing_status", None)
        if status == "COMPLETED":
            return uploaded.id
        if status in {"FAILED", "INVALID_FORMAT"}:
            raise RuntimeError(f"file ingestion failed for {uploaded.id}: {status}")
        time.sleep(5)
    raise TimeoutError(f"file {uploaded.id} not ready within {timeout}s")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--launch", action="store_true")
    args = parser.parse_args(argv)
    settings = dict(SETTINGS)
    if args.config:
        for k, v in json.loads(args.config.read_text()).items():
            if k in LOCAL_ONLY:
                continue
            if k not in SETTINGS:
                parser.error(f"unknown setting {k!r}")
            settings[k] = v
    print(json.dumps(settings, indent=2))
    for name in ("train.jsonl", "dev.jsonl"):
        if not (args.data / "sft" / name).is_file():
            parser.error(f"missing {args.data / 'sft' / name}; run scripts/build_dataset.py")
    if not args.launch:
        print("Preview only. Add --launch to upload and start a billed job.")
        return 0
    from together import Together
    client = Together()
    staged = args.data / "together"
    staged.mkdir(exist_ok=True)
    for name in ("train.jsonl", "dev.jsonl"):
        print(f"{name}: {_conversational(args.data / 'sft' / name, staged / name)} rows staged")
    train_id = upload_ready(client, staged / "train.jsonl")
    dev_id = upload_ready(client, staged / "dev.jsonl")
    job = client.fine_tuning.create(training_file=train_id, validation_file=dev_id, **settings)
    record = {"job_id": job.id, "settings": settings, "train_file": train_id, "dev_file": dev_id, "data": str(args.data)}
    (args.data / "together" / f"job-{job.id}.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"training job: {job.id}  (record saved under {staged})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
