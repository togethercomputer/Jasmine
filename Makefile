.PHONY: test smoke lock fetch data render train eval serve
PY ?= python
DATA ?= data/v1
RUN ?= runs/qdm-4b-v0
CONFIG ?= configs/sft-qwen3.5-4b.json
TOKENIZER ?= Qwen/Qwen3.5-4B

test:
	$(PY) -m unittest discover -s tests -t . -v

smoke:
	$(PY) scripts/smoke_e2e.py --workdir /tmp/qdm-smoke

lock:
	$(PY) scripts/lock_sources.py

fetch:
	$(PY) scripts/fetch_sources.py

data:
	$(PY) scripts/build_dataset.py --output $(DATA) --strict
	$(PY) scripts/validate_dataset.py $(DATA)

render:
	$(PY) -m qdm.data.render $(DATA) --tokenizer $(TOKENIZER)

train:
	$(PY) train/train_lora.py --config $(CONFIG) --data $(DATA) --output $(RUN) --merge

eval:
	$(PY) -m qdm.evaluate --provider local --model $(RUN)/merged --records $(DATA)/records/dev.jsonl --output outputs/$(notdir $(RUN))/dev
	$(PY) -m qdm.calibrate outputs/$(notdir $(RUN))/dev/results.jsonl --output outputs/$(notdir $(RUN))/temperatures.json
	$(PY) -m qdm.evaluate --provider local --model $(RUN)/merged --records $(DATA)/records/test_frame.jsonl --output outputs/$(notdir $(RUN))/test_frame
	$(PY) -m qdm.report outputs/$(notdir $(RUN))/test_frame/results.jsonl --calibrate outputs/$(notdir $(RUN))/dev/results.jsonl

serve:
	serve/vllm.sh $(RUN)/merged $(notdir $(RUN))
