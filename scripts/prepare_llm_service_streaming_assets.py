#!/usr/bin/env python3
import json
from pathlib import Path


ROOT = Path("/mnt/users/fengbailong-20250924/llm_service_timestamp")
QA_DIR = ROOT / "qa"

SPECS = [
    (
        "egolife_service_mcq_timestamped_4choice_full.json",
        "egolife_service_mcq_streaming_4choice_full.json",
        "egolife_service_mcq",
    ),
    (
        "egolife_service_scq.json",
        "egolife_service_scq_streaming_full.json",
        "egolife_service_scq",
    ),
    (
        "egolife_service_tf.json",
        "egolife_service_tf_streaming_full.json",
        "egolife_service_tf",
    ),
]


def add_timestamped_video_path(item: dict, video_group: str) -> dict:
    qid = item.get("id")
    if qid is None:
        raise ValueError(f"Missing id in {video_group}: {item}")

    rel_path = f"videos/{video_group}/{video_group}_q{qid}.mp4"
    abs_path = ROOT / rel_path
    if not abs_path.exists():
        raise FileNotFoundError(f"Missing timestamped video for id={qid}: {abs_path}")

    updated = dict(item)
    updated["timestamped_video_path"] = rel_path
    updated["streaming_eval"] = True
    updated["streaming_video_root"] = str(ROOT)
    return updated


def main() -> None:
    for input_name, output_name, video_group in SPECS:
        input_path = QA_DIR / input_name
        output_path = QA_DIR / output_name

        with input_path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        updated = [add_timestamped_video_path(item, video_group) for item in data]

        with output_path.open("w", encoding="utf-8") as f:
            json.dump(updated, f, ensure_ascii=False, indent=2)
            f.write("\n")

        print(f"{output_path}: {len(updated)} items")


if __name__ == "__main__":
    main()
