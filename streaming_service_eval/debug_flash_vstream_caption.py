#!/usr/bin/env python3
"""Minimal Flash-VStream video-caption sanity check.

This script intentionally avoids lmms-eval task logic. It loads Flash-VStream,
streams sampled video frames into the model memory, then asks for a plain video
description. The goal is to verify whether the model can produce meaningful
visual text before debugging service-trigger prompts.
"""

import argparse
import contextlib
import json
import re
import sys
from pathlib import Path

import torch
from decord import VideoReader, cpu

from flash_vstream.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
from flash_vstream.conversation import SeparatorStyle, conv_templates
from flash_vstream.mm_utils import KeywordsStoppingCriteria, get_model_name_from_path, tokenizer_image_token
from flash_vstream.model.builder import load_pretrained_model
from flash_vstream.utils import disable_torch_init


def hhmmss(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    hh = seconds // 3600
    mm = (seconds % 3600) // 60
    ss = seconds % 60
    return f"{hh:02d}:{mm:02d}:{ss:02d}"


def sample_indices(video_len: int, original_fps: float, sample_fps: float, max_frames: int) -> list[int]:
    stride = max(1, int(round(original_fps / sample_fps)))
    indices = list(range(0, video_len, stride))
    if max_frames > 0 and len(indices) > max_frames:
        step = (len(indices) - 1) / float(max_frames - 1)
        indices = [indices[round(i * step)] for i in range(max_frames)]
    return indices


def ask(model, tokenizer, prompt: str, conv_mode: str, max_new_tokens: int, temperature: float) -> str:
    conv = conv_templates[conv_mode].copy()
    query = DEFAULT_IMAGE_TOKEN + "\n" + prompt
    conv.append_message(conv.roles[0], query)
    conv.append_message(conv.roles[1], None)
    full_prompt = conv.get_prompt()

    input_ids = tokenizer_image_token(
        full_prompt,
        tokenizer,
        IMAGE_TOKEN_INDEX,
        return_tensors="pt",
    ).unsqueeze(0).to(model.device)

    stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
    stopping_criteria = KeywordsStoppingCriteria([stop_str], tokenizer, input_ids)

    with torch.inference_mode(), contextlib.redirect_stdout(sys.stderr):
        output_ids = model.generate(
            input_ids,
            images=None,
            do_sample=temperature > 0,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            use_cache=True,
            stopping_criteria=[stopping_criteria],
        )

    output = tokenizer.decode(output_ids[0, input_ids.shape[1] :], skip_special_tokens=True).strip()
    if output.endswith(stop_str):
        output = output[: -len(stop_str)].strip()
    return output


def stream_caption_prompt(current_time: str, start_time: str, end_time: str) -> str:
    return f"""You are receiving a video stream in chronological order.

Timestamp information:
- There may be several visible text overlays in the video.
- The top-left overlay, when present, is the original egocentric camera clock, for example "17:01:30:00" and "DAY3". It is an absolute recording-time label and should NOT be used as the relative event time.
- The top-right overlay, when present, is a participant or recording id, for example "A3_TASHA". It is not a time.
- The bottom-right overlay, when present, is the added benchmark timestamp, formatted like "Time: HH:MM:SS.mmm". This is the relative time from the start of the provided clipped video.
- If you can read the bottom-right "Time:" overlay, mention it. If you cannot read it clearly, use the externally provided stream time below.

Externally provided stream time:
- Current stream time: {current_time}
- Newly added frame window: {start_time} to {end_time}

Task:
Describe what is visible in the video stream so far, focusing on the newest window.
Mention the main scene, people, objects, actions, and any service-relevant event.
Start your answer with exactly: [{current_time}]
Do not invent subtitles or audio.
"""


def load_scq_doc(path: str, item_id: int) -> dict:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    for item in data:
        if int(item.get("id", -1)) == int(item_id):
            return item
    raise ValueError(f"Could not find id={item_id} in {path}")


def scq_trigger_prompt(
    doc: dict,
    current_time: str,
    start_time: str,
    end_time: str,
    evidence_json: bool = False,
) -> str:
    choices = "\n".join(str(choice) for choice in doc.get("choices", []))
    letters = []
    for idx, choice in enumerate(doc.get("choices", [])):
        text = str(choice).strip()
        if len(text) >= 1 and text[0].isalpha():
            letters.append(text[0].upper())
        else:
            letters.append(chr(ord("A") + idx))
    valid_letters = ", ".join(letters)

    common = f"""You are receiving a video stream in chronological order.

Timestamp information:
- The top-left overlay, when present, is the original egocentric camera clock. Do not use it as the relative event time.
- The top-right overlay, when present, is a participant or recording id. It is not a time.
- The bottom-right overlay, when present, is the benchmark relative timestamp. If it is unclear, use the externally provided stream time.
- Current stream time: {current_time}
- Newly added frame window: {start_time} to {end_time}

Online service-trigger task:
At this checkpoint, decide whether the assistant should trigger one of the candidate services RIGHT NOW.
Use only the video evidence observed so far, especially the newest frame window.

Question:
{doc.get("question", "Which service best matches the current video scene?")}

Options:
{choices}

Conservative decision rule:
- Output PASS if the current visual evidence is not enough, if the service need is only a guess, or if multiple options remain plausible.
- Output PASS if the event may happen later but is not clearly happening now.
- Output a single option letter only when the current video clearly supports triggering that service now.
- Do not output explanations.
"""

    if not evidence_json:
        return f"""{common}

Valid outputs:
PASS
{valid_letters}
"""

    return f"""{common}

Evidence-first output protocol:
First identify the CURRENT visible evidence. Then decide.

Return JSON only with exactly these keys:
{{"scene":"<where this appears to happen>","people_objects":"<visible people and objects>","actions":"<visible actions in the newest window>","matched_option":"<letter or null>","decision":"PASS or one letter"}}

Strict rules:
- The "scene", "people_objects", and "actions" fields must describe visual content, not timestamps.
- Do not put only a time range in any evidence field.
- The evidence must include at least two visual categories among scene, people, objects, and actions.
- If the visible evidence does not directly match an option, set "matched_option" to null and "decision" to "PASS".
- If the option requires speech, messages, social media content, reminders, or other information not visible in the video, output PASS unless that information is clearly visible on screen.
- Do not choose an option because it sounds plausible from the overall setting.
- Only choose a letter when the visible evidence directly supports triggering that option now.
- If you cannot describe the current visual scene, people/objects, and actions, output JSON with "matched_option": null and "decision": "PASS".
"""


def scq_confidence_prompt(doc: dict, current_time: str, start_time: str, end_time: str) -> str:
    choices = "\n".join(str(choice) for choice in doc.get("choices", []))
    letters = []
    for idx, choice in enumerate(doc.get("choices", [])):
        text = str(choice).strip()
        letters.append(text[0].upper() if text and text[0].isalpha() else chr(ord("A") + idx))
    score_items = ", ".join(f'"{letter}":0' for letter in letters)

    return f"""You are receiving a video stream in chronological order.

Timestamp information:
- The top-left overlay, when present, is the original egocentric camera clock. Do not use it as the relative event time.
- The top-right overlay, when present, is a participant or recording id. It is not a time.
- The bottom-right overlay, when present, is the benchmark relative timestamp. If it is unclear, use the externally provided stream time.
- Current stream time: {current_time}
- Newly added frame window: {start_time} to {end_time}

Online confidence-scoring task:
At this checkpoint, allocate a probability distribution over candidate services for what should be triggered RIGHT NOW.
Use only the video evidence observed so far, especially the newest frame window.

Question:
{doc.get("question", "Which service best matches the current video scene?")}

Options:
{choices}

Scoring rules:
- Score each option as an integer percentage from 0 to 100.
- The scores across all options MUST add up to exactly 100.
- 0 means no visible support for triggering this option now.
- 30 means weak or indirect visual support.
- 60 means plausible but not clearly enough to trigger.
- Above 60 means the current visual evidence clearly supports triggering this option now.
- If an option requires speech, messages, social media content, reminders, or other information not visible in the video, keep its score at or below 60 unless that information is clearly visible on screen.
- Do not score an option high just because it sounds plausible from the overall setting.
- If no option is clearly supported, still distribute 100 points according to relative plausibility, but keep every option at or below 60.

Evidence requirements:
- Describe visual evidence using scene, people_objects, and actions.
- Do not put only a time range in the evidence fields.

Return JSON only in this exact shape:
{{"scene":"<visible scene>","people_objects":"<visible people and objects>","actions":"<visible actions>","scores":{{{score_items}}}}}
"""


def scq_final_choice_prompt(doc: dict, final_time: str) -> str:
    choices = "\n".join(str(choice) for choice in doc.get("choices", []))
    letters = []
    for idx, choice in enumerate(doc.get("choices", [])):
        text = str(choice).strip()
        letters.append(text[0].upper() if text and text[0].isalpha() else chr(ord("A") + idx))
    valid_letters = ", ".join(letters)

    return f"""The video stream has ended at {final_time}.

You did not confidently trigger a service during the online checkpoints.
Now you must choose the single best option for this video using all visual evidence stored in memory.

Question:
{doc.get("question", "Which service best matches this video scene?")}

Options:
{choices}

Final-answer rules:
- You must output exactly one option letter.
- Choose the option that best matches the overall visible video evidence.
- If some options require speech, messages, or text that is not visible, prefer the option with the strongest visual support.
- Do not output PASS.
- Valid option letters are: {valid_letters}.

Return JSON only:
{{"decision":"<one letter>","time":"{final_time}","forced_final":true}}
"""


def parse_trigger_output(text: str, valid_letters: list[str]) -> str:
    payload = None
    start = str(text).find("{")
    end = str(text).rfind("}")
    if 0 <= start < end:
        try:
            payload = json.loads(str(text)[start : end + 1])
        except Exception:
            payload = None

    if isinstance(payload, dict):
        evidence_text = " ".join(
            str(payload.get(key) or "")
            for key in ("visible_evidence", "scene", "people_objects", "actions")
        )
        evidence_letters = re.sub(r"[^A-Za-z]", "", evidence_text)
        if len(evidence_letters) < 12:
            return "PASS"
        value = payload.get("decision") or payload.get("answer") or payload.get("option")
        if value is not None:
            normalized_value = str(value).strip().upper()
            if normalized_value == "PASS":
                return "PASS"
            if normalized_value in set(valid_letters):
                return normalized_value

    normalized = str(text).strip().upper()
    if "PASS" in normalized or normalized in {"WAIT", "NO", "NONE", "NOT YET"}:
        return "PASS"
    exact = re.fullmatch(r"\s*([A-Z])\s*", normalized)
    if exact and exact.group(1) in set(valid_letters):
        return exact.group(1)
    decision_match = re.search(r'"?(?:decision|answer|option)"?\s*[:=]\s*"?([A-Z])"?', normalized)
    if decision_match and decision_match.group(1) in set(valid_letters):
        return decision_match.group(1)
    valid = set(valid_letters)
    tokens = re.findall(r"(?<![A-Z])([A-Z])(?![A-Z])", normalized)
    for token in tokens:
        if token in valid:
            return token
    return "PASS"


def safe_score(value) -> float | None:
    try:
        score = float(value)
    except (TypeError, ValueError):
        return None
    if score > 1.0 and score <= 100.0:
        score = score / 100.0
    return max(0.0, min(1.0, score))


def parse_confidence_output(
    text: str,
    valid_letters: list[str],
    threshold: float,
) -> tuple[str, dict[str, float], str | None, float | None]:
    payload = None
    start = str(text).find("{")
    end = str(text).rfind("}")
    if 0 <= start < end:
        try:
            payload = json.loads(str(text)[start : end + 1])
        except Exception:
            payload = None

    scores = {}
    if isinstance(payload, dict):
        evidence_text = " ".join(
            str(payload.get(key) or "")
            for key in ("visible_evidence", "scene", "people_objects", "actions")
        )
        evidence_letters = re.sub(r"[^A-Za-z]", "", evidence_text)

        score_payload = payload.get("scores") or payload.get("score") or payload.get("confidences")
        if isinstance(score_payload, dict):
            for key, value in score_payload.items():
                letter = str(key).strip().upper()[:1]
                score = safe_score(value)
                if letter in set(valid_letters) and score is not None:
                    scores[letter] = score
        elif isinstance(score_payload, list):
            for idx, value in enumerate(score_payload):
                if idx >= len(valid_letters):
                    break
                score = safe_score(value)
                if score is not None:
                    scores[valid_letters[idx]] = score

        for letter in valid_letters:
            if letter not in scores:
                score = safe_score(payload.get(letter) or payload.get(letter.lower()))
                if score is not None:
                    scores[letter] = score

        if len(evidence_letters) < 12:
            return "PASS", scores, None, None

    if not scores:
        for letter in valid_letters:
            match = re.search(rf'["\']?{letter}["\']?\s*[:=]\s*([01](?:\.\d+)?|100|[1-9]\d?)', str(text), re.I)
            if match:
                score = safe_score(match.group(1))
                if score is not None:
                    scores[letter] = score

    if not scores:
        return "PASS", {}, None, None

    for letter in valid_letters:
        scores.setdefault(letter, 0.0)

    score_total = sum(scores.get(letter, 0.0) for letter in valid_letters)
    if score_total > 1.05:
        scores = {letter: scores.get(letter, 0.0) / score_total for letter in valid_letters}

    best_letter = max(valid_letters, key=lambda letter: scores.get(letter, 0.0))
    best_score = scores.get(best_letter, 0.0)
    decision = best_letter if best_score > threshold else "PASS"
    return decision, scores, best_letter, best_score


def parse_final_choice(text: str, valid_letters: list[str]) -> str:
    valid_set = set(valid_letters)
    payload = None
    start = str(text).find("{")
    end = str(text).rfind("}")
    if 0 <= start < end:
        try:
            payload = json.loads(str(text)[start : end + 1])
        except Exception:
            payload = None
    if isinstance(payload, dict):
        value = payload.get("decision") or payload.get("answer") or payload.get("option")
        if value is not None:
            match = re.fullmatch(r"\s*([A-Z])\s*", str(value).upper())
            if match and match.group(1) in valid_set:
                return match.group(1)

    for key in ("decision", "answer", "option"):
        match = re.search(rf'["\']?{key}["\']?\s*[:=]\s*["\']?\s*([A-Z])\s*["\']?', str(text), re.I)
        if match and match.group(1).upper() in valid_set:
            return match.group(1).upper()

    normalized = str(text).strip().upper()
    exact = re.fullmatch(r"\s*([A-Z])\s*", normalized)
    if exact and exact.group(1) in valid_set:
        return exact.group(1)
    return valid_letters[0] if valid_letters else "A"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--video-path", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-base", default=None)
    parser.add_argument("--conv-mode", default="vicuna_v1")
    parser.add_argument("--sample-fps", type=float, default=1.0)
    parser.add_argument("--max-frames", type=int, default=32)
    parser.add_argument("--chunk-size", type=int, default=8)
    parser.add_argument("--video-max-frames", type=int, default=1200)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--prompt",
        default="Describe the video in detail. Mention the main scene, actions, objects, and any visible timestamp overlay.",
    )
    parser.add_argument("--stream-caption", action="store_true")
    parser.add_argument("--trigger-scq", action="store_true")
    parser.add_argument("--trigger-evidence-json", action="store_true")
    parser.add_argument("--trigger-confidence", action="store_true")
    parser.add_argument("--confidence-threshold", type=float, default=0.6)
    parser.add_argument("--force-final-choice", action="store_true")
    parser.add_argument("--qa-path", default="")
    parser.add_argument("--item-id", type=int, default=1021)
    parser.add_argument("--stop-on-choice", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--load-8bit", action="store_true")
    parser.add_argument("--load-4bit", action="store_true")
    args = parser.parse_args()

    video_path = Path(args.video_path)
    if not video_path.exists():
        raise FileNotFoundError(video_path)

    disable_torch_init()
    model_name = get_model_name_from_path(args.model_path)
    with contextlib.redirect_stdout(sys.stderr):
        tokenizer, model, image_processor, _ = load_pretrained_model(
            args.model_path,
            args.model_base,
            model_name,
            args.load_8bit,
            args.load_4bit,
            device=args.device,
        )
    model.eval()
    model.use_video_streaming_mode = True
    model.config.video_max_frames = args.video_max_frames
    model.video_embedding_memory = []

    vr = VideoReader(str(video_path), ctx=cpu(0))
    original_fps = float(vr.get_avg_fps())
    indices = sample_indices(len(vr), original_fps, args.sample_fps, args.max_frames)

    output_path = Path(args.output)
    stream_output_path = output_path.with_suffix(".jsonl")
    stream_captions = []
    trigger_events = []
    scq_doc = load_scq_doc(args.qa_path, args.item_id) if args.trigger_scq else None
    valid_letters = []
    if scq_doc is not None:
        for idx, choice in enumerate(scq_doc.get("choices", [])):
            text = str(choice).strip()
            valid_letters.append(text[0].upper() if text and text[0].isalpha() else chr(ord("A") + idx))

    for start in range(0, len(indices), args.chunk_size):
        batch_indices = indices[start : start + args.chunk_size]
        frames = vr.get_batch(batch_indices).asnumpy()
        pixel_values = image_processor.preprocess(frames, return_tensors="pt")["pixel_values"]
        pixel_values = pixel_values.unsqueeze(0).to(model.device, dtype=torch.float16)
        with torch.inference_mode(), contextlib.redirect_stdout(sys.stderr):
            model.embed_video_streaming(pixel_values)

        if args.stream_caption:
            start_time = hhmmss(batch_indices[0] / original_fps)
            end_time = hhmmss(batch_indices[-1] / original_fps)
            prompt = stream_caption_prompt(end_time, start_time, end_time)
            caption = ask(model, tokenizer, prompt, args.conv_mode, args.max_new_tokens, args.temperature)
            item = {
                "chunk_index": len(stream_captions),
                "start_frame": batch_indices[0],
                "end_frame": batch_indices[-1],
                "start_time": start_time,
                "end_time": end_time,
                "caption": caption,
            }
            stream_captions.append(item)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with stream_output_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
            print(json.dumps(item, ensure_ascii=False), flush=True)

        if args.trigger_scq:
            start_time = hhmmss(batch_indices[0] / original_fps)
            end_time = hhmmss(batch_indices[-1] / original_fps)
            if args.trigger_confidence:
                prompt = scq_confidence_prompt(scq_doc, end_time, start_time, end_time)
            else:
                prompt = scq_trigger_prompt(
                    scq_doc,
                    end_time,
                    start_time,
                    end_time,
                    evidence_json=args.trigger_evidence_json,
                )
            raw = ask(model, tokenizer, prompt, args.conv_mode, args.max_new_tokens, args.temperature)
            scores = None
            best_option = None
            best_confidence = None
            if args.trigger_confidence:
                decision, scores, best_option, best_confidence = parse_confidence_output(
                    raw,
                    valid_letters,
                    args.confidence_threshold,
                )
            else:
                decision = parse_trigger_output(raw, valid_letters)
            item = {
                "chunk_index": len(trigger_events),
                "start_frame": batch_indices[0],
                "end_frame": batch_indices[-1],
                "start_time": start_time,
                "end_time": end_time,
                "decision": decision,
                "raw": raw,
            }
            if scores is not None:
                item["scores"] = scores
                item["best_option"] = best_option
                item["best_confidence"] = best_confidence
                item["confidence_threshold"] = args.confidence_threshold
            trigger_events.append(item)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with stream_output_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
            print(json.dumps(item, ensure_ascii=False), flush=True)
            if args.stop_on_choice and decision != "PASS":
                break

    caption = None
    if not args.stream_caption and not args.trigger_scq:
        caption = ask(model, tokenizer, args.prompt, args.conv_mode, args.max_new_tokens, args.temperature)

    first_trigger = next((item for item in trigger_events if item.get("decision") != "PASS"), None)
    forced_final = None
    if args.trigger_scq and args.force_final_choice and first_trigger is None:
        final_time = hhmmss(indices[-1] / original_fps) if indices else "00:00:00"
        raw = ask(
            model,
            tokenizer,
            scq_final_choice_prompt(scq_doc, final_time),
            args.conv_mode,
            args.max_new_tokens,
            args.temperature,
        )
        decision = parse_final_choice(raw, valid_letters)
        forced_final = {
            "chunk_index": len(trigger_events),
            "start_frame": indices[-1] if indices else None,
            "end_frame": indices[-1] if indices else None,
            "start_time": final_time,
            "end_time": final_time,
            "decision": decision,
            "raw": raw,
            "forced_final": True,
        }
        trigger_events.append(forced_final)
        with stream_output_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(forced_final, ensure_ascii=False) + "\n")
        print(json.dumps(forced_final, ensure_ascii=False), flush=True)
        first_trigger = forced_final

    payload = {
        "model_path": args.model_path,
        "video_path": str(video_path),
        "original_fps": original_fps,
        "video_frames": len(vr),
        "sample_fps": args.sample_fps,
        "sampled_frames": len(indices),
        "sampled_first_index": indices[0] if indices else None,
        "sampled_last_index": indices[-1] if indices else None,
        "prompt": args.prompt,
        "caption": caption,
        "stream_caption": args.stream_caption,
        "trigger_scq": args.trigger_scq,
        "trigger_evidence_json": args.trigger_evidence_json,
        "trigger_confidence": args.trigger_confidence,
        "confidence_threshold": args.confidence_threshold,
        "force_final_choice": args.force_final_choice,
        "stream_output_path": str(stream_output_path) if args.stream_caption else None,
        "stream_captions": stream_captions,
        "trigger_output_path": str(stream_output_path) if args.trigger_scq else None,
        "trigger_item_id": args.item_id if args.trigger_scq else None,
        "question": scq_doc.get("question") if scq_doc else None,
        "choices": scq_doc.get("choices") if scq_doc else None,
        "gold_letter": scq_doc.get("gold_letter") if scq_doc else None,
        "relative_service_time_range": scq_doc.get("relative_service_time_range") if scq_doc else None,
        "trigger_events": trigger_events,
        "first_trigger": first_trigger,
        "forced_final": forced_final,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
