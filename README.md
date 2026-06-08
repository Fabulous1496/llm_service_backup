# llm_service_backup

Backup of LLM service evaluation code, streaming-video evaluation code, environment dependencies, and existing evaluation results.

## Contents

- `envs/lmms-eval/`
  - `requirements.txt`: `pip freeze` from `/mnt/public/apps/miniconda3/envs/lmms-eval`
  - `environment.yml`: conda export without build strings
  - `conda-list.txt`: full `conda list` snapshot
- `envs/flash-vstream/`
  - `requirements.txt`: `pip freeze` from `/mnt/public/apps/miniconda3/envs/flash-vstream`
  - `environment.yml`: conda export without build strings
  - `conda-list.txt`: full `conda list` snapshot
- `lmms-eval/`: LMMS evaluation code copied from the local working tree.
- `streaming_service_eval/`: added streaming-video evaluation code.
- `external/`: third-party Flash-VStream source tree used by the streaming-video evaluation workflow, excluding its nested `.git` metadata and demo video.
- `slurm_tasks/`: evaluation SLURM jobs.
- `scripts/`: helper scripts for evaluation/data preparation.
- `lmms_eval_outputs/`: existing evaluation results from `/mnt/users/fengbailong-20250924/lmms_eval_outputs`.
- Root helper scripts such as `timestamp_llm_service.py`.

## Source Environment

- `lmms-eval`: Python 3.12.13
- `flash-vstream`: Python 3.10.20

## Notes

Large raw datasets, generated videos, model weights, caches, and private local configuration are intentionally excluded.
