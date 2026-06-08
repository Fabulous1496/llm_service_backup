#!/usr/bin/env python3
"""Template runner for wyccccc/TimeChatOnline-7B."""

import argparse
import json
from pathlib import Path


def run_model(request: dict, model_path: str) -> dict:
    raise NotImplementedError(
        "Connect the official yaolinli/TimeChat-Online eval.qwen2_5_vl code here. "
        "For SCQ/TF, return the first emitted response time on the overlay clock."
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--stream-fps", default="1")
    parser.add_argument("--tick-seconds", default="1")
    args, _ = parser.parse_known_args()

    request = json.loads(Path(args.request).read_text(encoding="utf-8"))
    payload = run_model(request, args.model_path)
    Path(args.output).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
