# Serving

Any OpenAI-compatible server works because the client sends plain chat completions with
`logprobs`, `top_logprobs`, a regex `response_format`, and `chat_template_kwargs.enable_thinking=false`.

| Target | Command | Notes |
|---|---|---|
| vLLM, one GPU | `serve/vllm.sh runs/<run>/merged <name>` | `--max-logprobs 24` so every option letter can be observed; regex via xgrammar |
| SGLang | `python -m sglang.launch_server --model-path runs/<run>/merged --served-model-name <name> --port 8000` | Together's production stack for Tev1 (SMG/SGLang); supports regex and logprobs |
| Together dedicated endpoint | `tg endpoints create <model_output_name> --hardware 1x_nvidia_h100_80gb_sxm --wait` | after `train/train_together.py`; then `--base-url https://api.together.ai/v1` |

Client:

```bash
python -m qdm.client examples/faithfulness-noul.json --base-url http://localhost:8000/v1 --model <name> \
  --temperatures outputs/dev/temperatures.json
```

Recommended production settings for a decision endpoint: temperature 0, `max_tokens` capped at
8 server-side, `n` fixed at 1, one GPU per replica, autoscaling on in-flight requests. Measure
decisions per second on your own hardware at your own prompt length before sizing.
