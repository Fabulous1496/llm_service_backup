# Streaming Service Evaluation

This directory contains the glue layer for evaluating online video models on
the LLM-service benchmark through lmms-eval.

## What lmms-eval supports now

The upstream-style lmms-eval interface already supports model wrappers that
return one string per sample through `generate_until`. It also has a
Cambrian-specific streaming model for VSI-SUPER count streaming, but that path
is task-specific and returns count lists. It is not a general interface for
"respond at time t" service tasks.

The added `streaming_external` model keeps lmms-eval's normal task/scoring
contract. It delegates model-specific online inference to an external runner:

```bash
python -m lmms_eval \
  --model streaming_external \
  --model_args runner=/path/to/runner.py,model_path=/path/to/model,stream_fps=1,tick_seconds=1 \
  --tasks egolife_service_scq_streaming_full \
  --batch_size 1 \
  --log_samples \
  --output_path /path/to/output
```

## Runner protocol

`streaming_external` calls the runner once per sample:

```bash
python runner.py \
  --request /path/to/request.json \
  --output /path/to/output.json \
  --model-path /path/to/model \
  --stream-fps 1 \
  --tick-seconds 1
```

The request JSON contains:

- `task_type`: `mcq`, `scq`, or `tf`
- `video_path`: timestamped video path
- `prompt`: the task prompt
- `doc`: the original QA item
- `stream_fps` and `tick_seconds`

Expected output:

- MCQ: final letters, for example `AB`, or JSON `{"answer":"AB"}`.
- SCQ: JSON `{"option":"A","time":"00:00:24"}`. The time is the first
  response time t on the visible overlay clock.
- TF: JSON `{"answer":true,"time":"00:00:24"}` for true, or
  `{"answer":false}` for false.

For SCQ and TF, existing service_rate metrics only average samples with the
correct answer/option. Wrong answers return NaN for service_rate and are skipped
by the service_rate aggregators.

## Prepared task names

- `egolife_service_mcq_streaming_4choice_full`
- `egolife_service_scq_streaming_full`
- `egolife_service_tf_streaming_full`

All three use timestamped full videos under:

```text
/mnt/users/fengbailong-20250924/llm_service_timestamp
```

## Model checkpoints

The download helper uses hf-mirror's `hfd.sh` and stores checkpoints under
`/mnt/users/fengbailong-20250924/models`:

```bash
bash streaming_service_eval/download_streaming_models.sh
```

Set `HF_USERNAME` and `HF_TOKEN` before running if a repository becomes gated.

## Model-specific runners

The framework is intentionally model-agnostic. Add one runner per official repo
once the repo code and dependencies are installed:

- Flash-VStream: `IVGSZ/Flash-VStream-7b`
- Dispider: `Mar2Ding/Dispider`
- TimeChat-Online: `wyccccc/TimeChatOnline-7B`

Use `runners/echo_runner.py` only for pipeline smoke tests.
