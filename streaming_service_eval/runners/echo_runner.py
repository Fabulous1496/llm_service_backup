#!/usr/bin/env python3
import argparse
import json
import re
from pathlib import Path


def _letters_from_choices(doc):
    letters = []
    for idx, choice in enumerate(doc.get("choices", [])):
        match = re.match(r"\s*([A-Z])\s*[.:)]", str(choice), flags=re.I)
        letters.append(match.group(1).upper() if match else chr(ord("A") + idx))
    return letters or ["A"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-path", default="")
    parser.add_argument("--stream-fps", default="1")
    parser.add_argument("--tick-seconds", default="1")
    args, _ = parser.parse_known_args()

    request = json.loads(Path(args.request).read_text(encoding="utf-8"))
    doc = request.get("doc", {})
    task_type = request.get("task_type", "unknown")
    letters = _letters_from_choices(doc)

    if task_type == "scq":
        payload = {"option": letters[0], "time": "00:00:00"}
    elif task_type == "tf":
        payload = {"answer": False}
    elif task_type == "mcq":
        payload = {"answer": letters[0]}
    else:
        payload = {"text": ""}

    Path(args.output).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
