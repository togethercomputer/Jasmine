"""LoRA SFT for a decision model on your own GPUs. Completion-only loss on the answer letter.

    python train/train_lora.py --config configs/sft-qwen3.5-4b.json --data data/v1 --output runs/qdm-4b-v0
    accelerate launch train/train_lora.py ...         # multi-GPU (DDP) with the same arguments

Reads sft/{train,dev}.jsonl, renders each row with the base model's chat template
(thinking disabled), masks everything but the answer letter + EOS in the labels, trains a
PEFT LoRA adapter, and saves the adapter, the merged model (--merge), the resolved settings,
and a run.json record. Settings come from the same JSON files used for the Together API path
(train/train_together.py); keys follow Together's fine-tuning API names so one config serves both.

Dependencies: pip install -e .[train]   (torch, transformers, peft, accelerate)
"""
from __future__ import annotations

import argparse
import faulthandler
import inspect
import json
import math
from multiprocessing import Pool
import os
from pathlib import Path
import signal
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

DEFAULTS = {
    "model": "Qwen/Qwen3.5-4B", "revision": None,
    "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.0, "lora_trainable_modules": "all-linear",
    "n_epochs": 2, "batch_size": 8, "gradient_accumulation_steps": 1, "learning_rate": 5e-5,
    "lr_scheduler_type": "cosine", "warmup_ratio": 0.03, "weight_decay": 0.0, "max_grad_norm": 1.0,
    "max_seq_length": 8192, "random_seed": 42, "n_evals": 8, "n_checkpoints": 4,
    "bf16": True, "gradient_checkpointing": True,
}
IGNORED_KEYS = {"_comment", "suffix", "training_method", "lora", "packing", "min_lr_ratio", "scheduler_num_cycles",
                "early_stopping_enabled", "train_on_inputs"}  # Together-API-only or implied here


def load_settings(path: Path | None, overrides: dict) -> dict:
    settings = dict(DEFAULTS)
    if path:
        for k, v in json.loads(path.read_text()).items():
            if k in IGNORED_KEYS:
                continue
            if k not in DEFAULTS:
                raise SystemExit(f"unknown setting {k!r} in {path}")
            settings[k] = v
    settings.update({k: v for k, v in overrides.items() if v is not None})
    return settings


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def encode(tokenizer, messages: list[dict], max_len: int) -> dict | None:
    """Token ids with labels = -100 everywhere except the completion (answer letter + EOS).

    The prompt is the chat template with the generation prompt and thinking disabled, exactly
    what inference sends; the completion is the letter plus the EOS token appended as text.
    Rendering the full chat instead would depend on how the template treats a trailing
    assistant turn (Qwen's inserts or omits an empty think block), so it is avoided.
    """
    prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    completion = messages[-1]["content"] + tokenizer.eos_token
    p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    c_ids = tokenizer(completion, add_special_tokens=False)["input_ids"]
    if tokenizer(prompt + completion, add_special_tokens=False)["input_ids"] != p_ids + c_ids:
        raise ValueError("prompt + completion do not tokenize independently; check the tokenizer")
    if len(p_ids) + len(c_ids) > max_len:
        return None
    return {"input_ids": p_ids + c_ids, "labels": [-100] * len(p_ids) + c_ids}


_WORKER_TOK = None


def _worker_init(model, revision):
    global _WORKER_TOK
    from transformers import AutoTokenizer
    _WORKER_TOK = AutoTokenizer.from_pretrained(model, revision=revision)


def _worker_encode(args):
    messages, max_len = args
    return encode(_WORKER_TOK, messages, max_len)


def encode_rows(rows, tokenizer, max_len, model=None, revision=None, workers=1):
    """Encode every row; with workers > 1 the Jinja rendering + tokenization is spread over processes
    (136k rows take ~20 min on one core, ~2 min on 12)."""
    if workers <= 1 or len(rows) < 2000:
        return [encode(tokenizer, r["messages"], max_len) for r in rows]
    with Pool(workers, initializer=_worker_init, initargs=(model, revision)) as pool:
        return pool.map(_worker_encode, [(r["messages"], max_len) for r in rows], chunksize=256)


class DecisionDataset:
    def __init__(self, rows, tokenizer, max_len, model=None, revision=None, workers=1):
        encoded = encode_rows(rows, tokenizer, max_len, model, revision, workers)
        self.items = [e for e in encoded if e is not None]
        self.dropped = len(encoded) - len(self.items)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate(tokenizer):
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    def _collate(batch):
        import torch
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), pad, dtype=torch.long)
        labels = torch.full((len(batch), n), -100, dtype=torch.long)
        mask = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            L = len(b["input_ids"])
            ids[i, :L] = torch.tensor(b["input_ids"])
            labels[i, :L] = torch.tensor(b["labels"])
            mask[i, :L] = 1
        return {"input_ids": ids, "labels": labels, "attention_mask": mask}
    return _collate


STALL_SECONDS = 10 * 60  # no step/eval batch/log for this long = hung collective; dump stacks and exit so the job retries
STEP_EVENT_EVERY = 50     # progress events in events.jsonl; bounds how precisely a preemption's lost work is known


def is_main_process() -> bool:
    """Rank 0 under torchrun / accelerate launch, or the only process."""
    return int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0"))) == 0


CHECKPOINT_WEIGHTS = ("adapter_model.safetensors", "adapter_model.bin", "model.safetensors", "pytorch_model.bin")


def latest_complete_checkpoint(checkpoints: Path) -> tuple[Path | None, list[str]]:
    """Newest checkpoint that finished writing, and the names of newer ones that did not.

    A pod can die mid-save (preemption, OOM kill): the directory exists but the weights or the
    trainer state are missing, and resuming from it fails on every retry. The Trainer writes
    trainer_state.json last, so its presence plus a weights file marks a complete checkpoint."""
    if not checkpoints.is_dir():
        return None, []
    skipped = []
    for ckpt in sorted(checkpoints.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]), reverse=True):
        if (ckpt / "trainer_state.json").is_file() and any((ckpt / name).is_file() for name in CHECKPOINT_WEIGHTS):
            return ckpt, skipped
        skipped.append(ckpt.name)
    return None, skipped


def rss_gb() -> float | None:
    """Resident host memory of this process in GiB (Linux), for the memory curve in events.jsonl."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1048576, 2)
    except OSError:
        pass
    return None


def log_event(output, event: str, any_rank: bool = False, **fields) -> None:
    """Append one line to <run>/events.jsonl: the run's timeline across pods and nodes.

    The file is what makes a preempted run auditable after the fact: when each pod started,
    how long it took to reach its first step, which checkpoint it resumed from, and how far the
    previous pod got. Rank 0 only; never raises (a full disk must not kill training)."""
    if not (any_rank or is_main_process()):
        return
    row = {"t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "ts": round(time.time(), 3), "event": event,
           "pod": os.environ.get("HOSTNAME"), "node": os.environ.get("NODE_NAME"), **fields}
    try:
        with open(Path(output) / "events.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
    except OSError as exc:
        print(f"warning: could not write event {event}: {exc}", flush=True)


def install_watchdog(TrainerCallback, output=None):
    """Heartbeat callback + thread. A DDP hang (0% GPU, ranks spinning) otherwise lasts forever:
    the first real run sat at step 6517 for six hours with no checkpoint. SIGUSR1 dumps stacks on demand."""
    faulthandler.register(signal.SIGUSR1, all_threads=True)

    class Heartbeat(TrainerCallback):
        def __init__(self):
            self.last, self.step, self.first = time.time(), 0, True

        def on_train_begin(self, args, state, control, **kwargs):
            if output is not None:
                log_event(output, "train_begin", step=state.global_step, max_steps=state.max_steps)
            return control

        def on_step_end(self, args, state, control, **kwargs):
            self.last, self.step = time.time(), state.global_step
            if output is not None and (self.first or state.global_step % STEP_EVENT_EVERY == 0):
                log_event(output, "first_step" if self.first else "step", step=state.global_step, rss_gb=rss_gb())
                self.first = False
            return control

        def on_evaluate(self, args, state, control, **kwargs):
            self.last = time.time()
            return control

        def on_prediction_step(self, args, state, control, **kwargs):  # the final dev eval is minutes long
            self.last = time.time()
            return control

        def on_log(self, args, state, control, **kwargs):
            self.last = time.time()
            return control

        def on_save(self, args, state, control, **kwargs):
            self.last = time.time()
            if state.is_world_process_zero:
                print(f"saved checkpoint at step {state.global_step}", flush=True)
                if output is not None:
                    log_event(output, "checkpoint", step=state.global_step)
            return control

    hb = Heartbeat()

    def watch():
        while True:
            time.sleep(60)
            idle = time.time() - hb.last
            if idle > STALL_SECONDS:
                sys.stderr.write(f"\nWATCHDOG: no step for {idle:.0f}s after step {hb.step}; dumping stacks and exiting 3\n")
                if output is not None:
                    log_event(output, "watchdog", any_rank=True, step=hb.step, idle_seconds=round(idle))  # whichever rank fires first
                faulthandler.dump_traceback(all_threads=True)
                sys.stderr.flush()
                os._exit(3)

    threading.Thread(target=watch, daemon=True).start()
    return hb


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--data", type=Path, required=True, help="dataset dir with sft/train.jsonl and sft/dev.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", help="override base model id or local path")
    parser.add_argument("--max-seq-length", type=int, dest="max_seq_length")
    parser.add_argument("--n-epochs", type=float, dest="n_epochs")
    parser.add_argument("--max-steps", type=int, default=-1, help="stop early (smoke tests)")
    parser.add_argument("--merge", action="store_true", help="also save merged full weights for serving")
    parser.add_argument("--no-bf16", action="store_true")
    parser.add_argument("--limit", type=int, help="use only the first N training rows (smoke tests)")
    parser.add_argument("--resume", action="store_true", help="continue from the last checkpoint in --output if one exists (preemptible nodes)")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="override any recipe key, e.g. --set batch_size=2 --set gradient_accumulation_steps=4")
    parser.add_argument("--workers", type=int,
                        default=max(1, min(16, (os.cpu_count() or 2) - 1) // int(os.environ.get("WORLD_SIZE", "1"))),
                        help="tokenization processes per rank (default: CPUs shared across DDP ranks)")
    args = parser.parse_args(argv)
    overrides = {"model": args.model, "max_seq_length": args.max_seq_length, "n_epochs": args.n_epochs}
    for item in args.set:
        key, _, raw = item.partition("=")
        if key not in DEFAULTS:
            parser.error(f"unknown setting {key!r} in --set")
        overrides[key] = json.loads(raw) if raw[:1] in "0123456789-[{tfn\"" and raw not in ("true", "false", "null") or raw in ("true", "false", "null") else raw
    settings = load_settings(args.config, overrides)
    if args.no_bf16:
        settings["bf16"] = False
    resume_from = None
    if args.output.exists():
        if not args.resume:
            parser.error(f"{args.output} exists; choose a fresh run directory or pass --resume")
        ckpt, incomplete = latest_complete_checkpoint(args.output / "checkpoints")
        if incomplete:
            print(f"skipping incomplete checkpoints (a pod died mid-save): {incomplete}")
            log_event(args.output, "incomplete_checkpoint", skipped=incomplete)
        if ckpt:
            resume_from = str(ckpt)
            print(f"resuming from {resume_from}")
        else:
            print(f"{args.output} exists but has no complete checkpoint; starting fresh")
    args.output.mkdir(parents=True, exist_ok=True)

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments, set_seed

    set_seed(settings["random_seed"])
    tok = AutoTokenizer.from_pretrained(settings["model"], revision=settings["revision"])
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    train_rows = read_jsonl(args.data / "sft" / "train.jsonl")
    if args.limit:
        train_rows = train_rows[: args.limit]
    dev_rows = read_jsonl(args.data / "sft" / "dev.jsonl")
    t_enc = time.time()
    train_ds = DecisionDataset(train_rows, tok, settings["max_seq_length"], settings["model"], settings["revision"], args.workers)
    dev_ds = DecisionDataset(dev_rows, tok, settings["max_seq_length"], settings["model"], settings["revision"], args.workers)
    print(f"encoded in {time.time() - t_enc:.0f}s with {args.workers} workers")
    log_event(args.output, "tokenized", seconds=round(time.time() - t_enc, 1), resume_from=Path(resume_from).name if resume_from else None)
    print(f"train {len(train_ds)} (+{train_ds.dropped} over max_seq_length) dev {len(dev_ds)} (+{dev_ds.dropped})")

    dtype = torch.bfloat16 if settings["bf16"] and torch.cuda.is_available() else torch.float32
    try:
        model = AutoModelForCausalLM.from_pretrained(settings["model"], revision=settings["revision"], dtype=dtype)
    except TypeError:  # transformers < 4.56 spells it torch_dtype
        model = AutoModelForCausalLM.from_pretrained(settings["model"], revision=settings["revision"], torch_dtype=dtype)
    if settings["gradient_checkpointing"]:
        try:  # non-reentrant checkpointing is the supported combination with PEFT + DDP
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    lora = LoraConfig(r=settings["lora_r"], lora_alpha=settings["lora_alpha"], lora_dropout=settings["lora_dropout"],
                      target_modules=settings["lora_trainable_modules"], task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    steps_per_epoch = max(1, math.ceil(len(train_ds) / (settings["batch_size"] * settings["gradient_accumulation_steps"])))
    total_steps = args.max_steps if args.max_steps > 0 else int(steps_per_epoch * settings["n_epochs"])
    eval_every = max(1, total_steps // max(1, settings["n_evals"]))
    save_every = max(1, min(250, total_steps // max(1, settings["n_checkpoints"])))  # a preemption costs at most ~4 min of 8-GPU steps
    targ_kwargs = dict(
        output_dir=str(args.output / "checkpoints"), per_device_train_batch_size=settings["batch_size"],
        per_device_eval_batch_size=settings["batch_size"], gradient_accumulation_steps=settings["gradient_accumulation_steps"],
        num_train_epochs=settings["n_epochs"], max_steps=args.max_steps, learning_rate=settings["learning_rate"],
        lr_scheduler_type=settings["lr_scheduler_type"],
        warmup_steps=int(round(total_steps * settings["warmup_ratio"])),  # warmup_ratio was removed in transformers 5
        weight_decay=settings["weight_decay"], max_grad_norm=settings["max_grad_norm"],
        bf16=dtype == torch.bfloat16, logging_steps=max(1, eval_every // 4), eval_strategy="steps", eval_steps=eval_every,
        save_strategy="steps", save_steps=save_every, save_total_limit=settings["n_checkpoints"],
        seed=settings["random_seed"], report_to=[], remove_unused_columns=False, dataloader_num_workers=0,
        group_by_length=False, ddp_timeout=900, save_on_each_node=False,
        # every LoRA parameter is used on every step; find_unused_parameters=True (the Trainer's default with
        # gradient checkpointing) is a known cause of silent DDP hangs and stalled the first 8-GPU run
        ddp_find_unused_parameters=False)
    accepted = set(inspect.signature(TrainingArguments.__init__).parameters)
    dropped = sorted(k for k in targ_kwargs if k not in accepted)
    if dropped:
        print(f"warning: this transformers does not accept TrainingArguments {dropped}; dropped")
    targs = TrainingArguments(**{k: v for k, v in targ_kwargs.items() if k in accepted})
    heartbeat = install_watchdog(TrainerCallback, args.output)
    trainer = Trainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=dev_ds, data_collator=collate(tok),
                      callbacks=[heartbeat])
    print(f"steps {total_steps}, eval every {eval_every}, save every {save_every}, checkpoints -> {targs.output_dir}", flush=True)
    t0 = time.time()
    result = trainer.train(resume_from_checkpoint=resume_from)
    metrics = trainer.evaluate()
    if not trainer.is_world_process_zero():
        return 0  # one writer for the adapter, the merged weights and run.json
    log_event(args.output, "train_end", step=trainer.state.global_step, eval_loss=metrics.get("eval_loss"))
    model.save_pretrained(str(args.output / "adapter"))
    tok.save_pretrained(str(args.output / "adapter"))
    if args.merge:
        merged = model.merge_and_unload()
        merged.save_pretrained(str(args.output / "merged"), safe_serialization=True)
        tok.save_pretrained(str(args.output / "merged"))
    run = {"settings": settings, "data": str(args.data), "train_rows": len(train_ds), "dev_rows": len(dev_ds),
           "dropped_over_max": {"train": train_ds.dropped, "dev": dev_ds.dropped},
           "train_metrics": result.metrics, "eval_metrics": metrics, "wall_seconds": time.time() - t0,
           "world_size": int(os.environ.get("WORLD_SIZE", "1")), "cuda": torch.cuda.is_available(),
           "resumed_from": resume_from}
    (args.output / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    log_event(args.output, "done", merged=bool(args.merge))
    print(json.dumps({"eval_loss": metrics.get("eval_loss"), "wall_seconds": run["wall_seconds"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
