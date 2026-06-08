#!/usr/bin/env python3
"""Flash-VStream runner for the lmms-eval streaming_external adapter.

The persistent mode keeps IVGSZ/Flash-VStream-7b loaded once and accepts one
JSON-line request at a time on stdin. Stdout is reserved for protocol replies;
model/library logs are redirected to stderr.
"""

import argparse
import contextlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import torch
from decord import VideoReader, cpu

from flash_vstream.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
from flash_vstream.conversation import SeparatorStyle, conv_templates
from flash_vstream.mm_utils import KeywordsStoppingCriteria, get_model_name_from_path, tokenizer_image_token
from flash_vstream.model.builder import load_pretrained_model
from flash_vstream.utils import disable_torch_init


OPTION_RE = re.compile(r'"?(?:option|answer|choice|letter)"?\s*[:=]\s*"?([A-Z])"?', re.I)
TIME_RE = re.compile(r"(\d{1,2})[:：](\d{2})[:：](\d{2})")
YES_RE = re.compile(r"\bYES\b", re.I)
NO_RE = re.compile(r"\bNO\b", re.I)
CONF_RE = re.compile(r'"?(?:confidence|score|probability)"?\s*[:=]\s*"?([01](?:\.\d+)?)"?', re.I)


def _hhmmss(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    hh = seconds // 3600
    mm = (seconds % 3600) // 60
    ss = seconds % 60
    return f"{hh:02d}:{mm:02d}:{ss:02d}"


def _parse_hhmmss(value) -> Optional[float]:
    if value is None:
        return None
    match = TIME_RE.fullmatch(str(value).strip().replace("：", ":"))
    if not match:
        return None
    hh, mm, ss = match.groups()
    return float(int(hh) * 3600 + int(mm) * 60 + int(ss))


def _gold_start_seconds(doc: dict) -> Optional[float]:
    payload = doc.get("relative_service_time_range") or doc.get("service_time_range") or {}
    return _parse_hhmmss(payload.get("start"))


def _valid_letters(doc: dict) -> List[str]:
    choices = doc.get("choices") or []
    letters = []
    for idx, choice in enumerate(choices):
        match = re.match(r"\s*([A-Z])\s*[\.:\)]", str(choice), flags=re.I)
        letters.append(match.group(1).upper() if match else chr(ord("A") + idx))
    return letters


def _choice_body(choice: str) -> str:
    match = re.match(r"\s*[A-Z]\s*[\.:\)]\s*(.*)$", str(choice), flags=re.I)
    return match.group(1).strip() if match else str(choice).strip()


def _extract_json(text: str) -> Optional[dict]:
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        payload = json.loads(text[start : end + 1])
    except Exception:
        return None
    return payload if isinstance(payload, dict) else None


def _extract_option(text: str, valid_letters: List[str]) -> Optional[str]:
    valid = set(valid_letters)
    payload = _extract_json(text)
    if payload:
        value = payload.get("option") or payload.get("answer") or payload.get("choice") or payload.get("letter")
        if value is not None:
            for ch in str(value).upper():
                if ch in valid:
                    return ch

    match = OPTION_RE.search(text)
    if match and match.group(1).upper() in valid:
        return match.group(1).upper()

    normalized = text.strip().upper()
    if normalized in {"WAIT", "NONE", "NO", "NOT YET"}:
        return None

    for ch in normalized:
        if ch in valid:
            return ch
    return None


def _extract_ranked_letters(text: str, valid_letters: List[str]) -> List[str]:
    valid_set = set(valid_letters)
    payload = _extract_json(text)
    values = []

    if isinstance(payload, dict):
        value = (
            payload.get("ranking")
            or payload.get("ranked")
            or payload.get("order")
            or payload.get("options")
            or payload.get("answer")
            or payload.get("choice")
        )
        if value is not None:
            values = value if isinstance(value, list) else [value]
    elif isinstance(payload, list):
        values = payload

    letters = []
    for value in values:
        if isinstance(value, dict):
            value = value.get("option") or value.get("letter") or value.get("choice") or value.get("answer")
        if value is None:
            continue
        for ch in str(value).upper():
            if ch in valid_set and ch not in letters:
                letters.append(ch)

    if letters:
        return letters

    compact_lines = [line.strip() for line in str(text).splitlines() if line.strip()]
    for line in reversed(compact_lines):
        compact = re.sub(r"[^A-Za-z]", "", line).upper()
        if compact and all(ch in valid_set for ch in compact):
            ranked = []
            for ch in compact:
                if ch in valid_set and ch not in ranked:
                    ranked.append(ch)
            return ranked

    for match in re.finditer(r"(?<![A-Za-z])([A-Za-z])(?![A-Za-z])", str(text)):
        ch = match.group(1).upper()
        if ch in valid_set and ch not in letters:
            letters.append(ch)
    return letters


def _compact_prompt(prompt: str) -> str:
    # Keep task wording but replace the forced-final cue with online behavior.
    prompt = prompt.replace("Final JSON:", "").strip()
    return prompt


def _streaming_question(prompt: str, current_time: str) -> str:
    return f"""{_compact_prompt(prompt)}

Online streaming instruction:
You are observing the video only up to the current visible timestamp {current_time}.
Decide whether this exact moment is a good service trigger point.
Do not answer just because one option has become guessable.
Do not answer early only to identify the final correct option.
If the service should not be provided yet, output exactly WAIT.
If the currently observed scene shows that the service should be provided now, return JSON only:
{{"option":"<letter>","time":"{current_time}"}}
Do not explain.
"""


def _trigger_gate_question(prompt: str, current_time: str) -> str:
    return f"""{_compact_prompt(prompt)}

Current visible timestamp: {current_time}

Trigger gate:
Should the assistant provide one of the listed services RIGHT NOW?

Answer YES only if the currently observed video moment itself calls for a useful service response now.
Answer NO if the service is only generally plausible, if the decisive event has not happened yet, or if the best action is to keep watching.

Output exactly one token: YES or NO.
"""


def _trigger_option_question(prompt: str, current_time: str) -> str:
    return f"""{_compact_prompt(prompt)}

Current visible timestamp: {current_time}

You already decided this is a service trigger moment.
Choose the single listed service that should be provided now based on the visible scene and context.

Return JSON only:
{{"option":"<letter>","time":"{current_time}"}}
Do not explain.
"""


def _relevance_score_question(prompt: str, current_time: str, valid_letters: List[str]) -> str:
    score_items = ", ".join(f'"{letter}":0.0' for letter in valid_letters)
    return f"""{_compact_prompt(prompt)}

Current visible timestamp: {current_time}

Candidate service relevance scoring:
Score each listed service option for the CURRENTLY OBSERVED moment only.

Meaning of the score:
- 0.0: the service is unrelated to the current visible situation, or it is clearly not time to provide it.
- 0.3: the service is weakly plausible but the decisive event or need has not appeared yet.
- 0.6: the current scene already suggests this service may be useful now.
- 1.0: the current scene clearly calls for this service right now.

Important:
- Do not score a service high only because it might become useful later.
- Do not score a service high only because it is the most likely final answer.
- Use the current visible scene, objects, actions, people, speech context, and overlay time.
- Give every valid option a numeric score.

Return JSON only in this format:
{{"scores":{{{score_items}}},"best":"<best_letter>"}}
Do not explain.
"""


def _recent_window_question(prompt: str, service_time: str, frame_count: int) -> str:
    return f"""{_compact_prompt(prompt)}

Recent-window oracle-time evaluation:
You are shown only the most recent {frame_count} sampled frames ending at the annotated service time {service_time}.
The service trigger time is already given. Do not decide whether to wait.
Choose the single service option whose content best matches the visible recent context around {service_time}.

Return JSON only:
{{"option":"<letter>","time":"{service_time}"}}
Do not explain.
"""


def _rank_sweep_question(doc: dict, current_time: str, display_choices: List[str]) -> str:
    choices = "\n".join(display_choices)
    return f"""You are watching a timestamped video up to the current visible time {current_time}.

Task: rank the listed candidate services by how well they match the CURRENT observed video context.

Important:
- You must rank the services using only visual evidence observed up to now.
- Do not answer WAIT, NONE, or UNKNOWN.
- Do not always choose the first option; the option order may be shuffled.
- Put the service that is most appropriate to provide now first.
- If evidence is weak, still rank all options by best current match.

Question:
{doc.get("question", "Which service best matches the current video context?")}

Options:
{choices}

Output only the ranked option letters from best to worst, for example: CADB
Do not output explanations, words, punctuation, JSON, or timestamps.
"""


def _is_yes(text: str) -> bool:
    normalized = str(text).strip().upper()
    payload = _extract_json(text)
    if isinstance(payload, dict):
        value = payload.get("trigger") or payload.get("answer") or payload.get("decision")
        if value is not None:
            normalized = str(value).strip().upper()

    if normalized.startswith("YES"):
        return True
    if normalized.startswith("NO"):
        return False
    if YES_RE.search(normalized) and not NO_RE.search(normalized):
        return True
    return False


def _safe_float(value) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _extract_relevance_scores(text: str, valid_letters: List[str]) -> Dict[str, float]:
    valid_set = set(valid_letters)
    scores: Dict[str, float] = {}
    payload = _extract_json(text)

    if isinstance(payload, dict):
        score_payload = payload.get("scores") or payload.get("score") or payload.get("confidence")
        if isinstance(score_payload, dict):
            for key, value in score_payload.items():
                letter = str(key).strip().upper()[:1]
                score = _safe_float(value)
                if letter in valid_set and score is not None:
                    scores[letter] = max(0.0, min(1.0, score))

        elif isinstance(score_payload, list):
            for idx, value in enumerate(score_payload):
                if idx >= len(valid_letters):
                    break
                score = _safe_float(value)
                if score is not None:
                    scores[valid_letters[idx]] = max(0.0, min(1.0, score))

        for letter in valid_letters:
            if letter in scores:
                continue
            score = _safe_float(payload.get(letter) or payload.get(letter.lower()))
            if score is not None:
                scores[letter] = max(0.0, min(1.0, score))

        if not scores:
            option = _extract_option(text, valid_letters)
            conf_value = (
                payload.get("confidence")
                or payload.get("score")
                or payload.get("probability")
                or payload.get("relevance")
            )
            confidence = _safe_float(conf_value)
            if option is not None and confidence is not None:
                scores[option] = max(0.0, min(1.0, confidence))

    if scores:
        return scores

    option = _extract_option(text, valid_letters)
    conf_match = CONF_RE.search(text)
    confidence = _safe_float(conf_match.group(1)) if conf_match else None
    if option is not None and confidence is not None:
        return {option: max(0.0, min(1.0, confidence))}

    return {}


class FlashVStreamServiceRunner:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        disable_torch_init()
        model_name = get_model_name_from_path(args.model_path)
        with contextlib.redirect_stdout(sys.stderr):
            self.tokenizer, self.model, self.image_processor, _ = load_pretrained_model(
                args.model_path,
                args.model_base,
                model_name,
                args.load_8bit,
                args.load_4bit,
                device=args.device,
            )
        self.model.eval()
        self.model.use_video_streaming_mode = True
        if args.video_max_frames is not None:
            self.model.config.video_max_frames = args.video_max_frames

    def _reset_memory(self) -> None:
        self.model.video_embedding_memory = []

    def _embed_frames(self, frames) -> None:
        pixel_values = self.image_processor.preprocess(frames, return_tensors="pt")["pixel_values"]
        pixel_values = pixel_values.unsqueeze(0).to(self.model.device, dtype=torch.float16)
        with torch.inference_mode(), contextlib.redirect_stdout(sys.stderr):
            self.model.embed_video_streaming(pixel_values)

    def _ask(self, prompt: str) -> str:
        conv = conv_templates[self.args.conv_mode].copy()
        query = DEFAULT_IMAGE_TOKEN + "\n" + prompt
        conv.append_message(conv.roles[0], query)
        conv.append_message(conv.roles[1], None)
        full_prompt = conv.get_prompt()

        input_ids = tokenizer_image_token(
            full_prompt,
            self.tokenizer,
            IMAGE_TOKEN_INDEX,
            return_tensors="pt",
        ).unsqueeze(0).to(self.model.device)

        stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
        stopping_criteria = KeywordsStoppingCriteria([stop_str], self.tokenizer, input_ids)

        with torch.inference_mode(), contextlib.redirect_stdout(sys.stderr):
            output_ids = self.model.generate(
                input_ids,
                images=None,
                do_sample=self.args.temperature > 0,
                temperature=self.args.temperature,
                max_new_tokens=self.args.max_new_tokens,
                use_cache=True,
                stopping_criteria=[stopping_criteria],
            )

        output = self.tokenizer.decode(output_ids[0, input_ids.shape[1] :], skip_special_tokens=True).strip()
        if output.endswith(stop_str):
            output = output[: -len(stop_str)].strip()
        return output

    def run_scq(self, request: dict) -> dict:
        video_path = request.get("video_path")
        if not video_path:
            raise ValueError("Request has no video_path")

        doc = request.get("doc") or {}
        valid_letters = _valid_letters(doc)
        prompt = request.get("prompt") or ""
        stream_fps = float(request.get("stream_fps") or self.args.stream_fps)
        tick_seconds = max(1.0, float(request.get("tick_seconds") or self.args.tick_seconds))

        vr = VideoReader(str(video_path), ctx=cpu(0))
        original_fps = float(vr.get_avg_fps())
        stride = max(1, int(round(original_fps / stream_fps)))
        frame_indices = list(range(0, len(vr), stride))
        frames_per_tick = max(1, int(round(stream_fps * tick_seconds)))

        self._reset_memory()
        last_output = ""
        last_time = 0.0
        task_name = str(request.get("task", "")).lower()
        recent_window_mode = "recent_window" in task_name
        rank_sweep_mode = "rank_sweep" in task_name
        relevance_mode = "relevance_trigger" in task_name
        trigger_mode = "streaming_trigger" in task_name and not relevance_mode
        best_seen = {
            "option": None,
            "score": -1.0,
            "time": None,
            "raw": "",
        }

        if rank_sweep_mode:
            original_choices = doc.get("choices") or []
            original_letters = _valid_letters(doc)
            display_letters = [chr(ord("A") + idx) for idx in range(len(original_choices))]
            top_votes = Counter()
            borda_scores = defaultdict(float)
            first_top_time: Dict[str, str] = {}
            observations = []

            for tick_idx, start in enumerate(range(0, len(frame_indices), frames_per_tick)):
                batch_indices = frame_indices[start : start + frames_per_tick]
                frames = vr.get_batch(batch_indices).asnumpy()
                self._embed_frames(frames)

                current_seconds = batch_indices[-1] / original_fps
                last_time = current_seconds
                current_time = _hhmmss(current_seconds)
                n = len(original_choices)
                for rot in range(max(1, self.args.rank_sweep_rotations)):
                    offset = (tick_idx + rot) % max(1, n)
                    order = list(range(n))
                    order = order[offset:] + order[:offset]
                    display_to_original = {}
                    display_choices = []
                    for display_idx, original_idx in enumerate(order):
                        display_letter = display_letters[display_idx]
                        original_letter = original_letters[original_idx]
                        display_to_original[display_letter] = original_letter
                        display_choices.append(f"{display_letter}. {_choice_body(original_choices[original_idx])}")

                    raw_output = self._ask(_rank_sweep_question(doc, current_time, display_choices))
                    ranked_display = _extract_ranked_letters(raw_output, display_letters)
                    ranked_original = [
                        display_to_original[ch] for ch in ranked_display if ch in display_to_original
                    ]

                    if ranked_original:
                        top = ranked_original[0]
                        top_votes[top] += 1
                        first_top_time.setdefault(top, current_time)
                        for rank, letter in enumerate(ranked_original):
                            borda_scores[letter] += max(0, n - rank)

                    observations.append(
                        {
                            "time": current_time,
                            "rotation": rot,
                            "ranked": "".join(ranked_original),
                            "raw": raw_output[:120],
                        }
                    )

            if top_votes:
                option = max(original_letters, key=lambda ch: (top_votes[ch], borda_scores[ch]))
                return {
                    "option": option,
                    "time": first_top_time.get(option, _hhmmss(last_time)),
                    "top_votes": dict(top_votes),
                    "borda_scores": dict(borda_scores),
                    "observations": observations,
                }

            return {
                "no_trigger": True,
                "time": _hhmmss(last_time),
                "raw": "rank_sweep produced no parseable ranking",
                "observations": observations,
            }

        if recent_window_mode:
            target_seconds = _gold_start_seconds(doc)
            if target_seconds is None:
                target_seconds = 0.0
            target_frame = min(len(vr) - 1, max(0, int(round(target_seconds * original_fps))))
            recent_indices = [idx for idx in frame_indices if idx <= target_frame][-self.args.recent_window_frames :]
            if not recent_indices:
                recent_indices = [target_frame]

            frames = vr.get_batch(recent_indices).asnumpy()
            self._embed_frames(frames)

            service_time = _hhmmss(target_seconds)
            output = self._ask(_recent_window_question(prompt, service_time, len(recent_indices)))
            option = _extract_option(output, valid_letters)
            return {
                "option": option,
                "time": service_time,
                "recent_window_frames": len(recent_indices),
                "recent_window_start": _hhmmss(recent_indices[0] / original_fps),
                "recent_window_end": _hhmmss(recent_indices[-1] / original_fps),
                "raw": output,
            }

        for start in range(0, len(frame_indices), frames_per_tick):
            batch_indices = frame_indices[start : start + frames_per_tick]
            frames = vr.get_batch(batch_indices).asnumpy()
            self._embed_frames(frames)

            last_time = batch_indices[-1] / original_fps
            current_time = _hhmmss(last_time)

            if relevance_mode:
                score_output = self._ask(_relevance_score_question(prompt, current_time, valid_letters))
                last_output = score_output
                scores = _extract_relevance_scores(score_output, valid_letters)
                if scores:
                    option, score = max(scores.items(), key=lambda item: item[1])
                    if score > best_seen["score"]:
                        best_seen = {
                            "option": option,
                            "score": score,
                            "time": current_time,
                            "raw": score_output,
                        }
                    if score >= self.args.relevance_threshold:
                        return {
                            "option": option,
                            "time": current_time,
                            "confidence": score,
                            "scores": scores,
                            "raw": score_output,
                        }
                continue

            if trigger_mode:
                gate_output = self._ask(_trigger_gate_question(prompt, current_time))
                last_output = gate_output
                if not _is_yes(gate_output):
                    continue

                option_output = self._ask(_trigger_option_question(prompt, current_time))
                last_output = f"GATE={gate_output}\nOPTION={option_output}"
                option = _extract_option(option_output, valid_letters)
                if option is not None:
                    return {
                        "option": option,
                        "time": current_time,
                        "gate_raw": gate_output,
                        "raw": option_output,
                    }
                continue

            online_prompt = _streaming_question(prompt, current_time)
            last_output = self._ask(online_prompt)
            option = _extract_option(last_output, valid_letters)
            if option is not None:
                return {
                    "option": option,
                    "time": current_time,
                    "raw": last_output,
                }

        final_time = _hhmmss(last_time)
        if relevance_mode:
            return {
                "no_trigger": True,
                "time": final_time,
                "best_option": best_seen["option"],
                "best_confidence": best_seen["score"] if best_seen["score"] >= 0 else None,
                "best_time": best_seen["time"],
                "raw": last_output,
                "best_raw": best_seen["raw"],
            }

        if trigger_mode:
            return {
                "no_trigger": True,
                "time": final_time,
                "raw": last_output,
            }

        final_prompt = f"""{_compact_prompt(prompt)}

The streamed video has ended at {final_time}. Return the final JSON answer now.
Use this exact time if you did not identify an earlier service time: {final_time}.
"""
        last_output = self._ask(final_prompt)
        option = _extract_option(last_output, valid_letters)
        if option is None and valid_letters:
            option = valid_letters[0]
        return {
            "option": option,
            "time": final_time,
            "raw": last_output,
        }

    def run(self, request: dict) -> dict:
        task_type = str(request.get("task_type", "")).lower()
        if task_type == "scq":
            return self.run_scq(request)
        raise NotImplementedError(f"Flash-VStream runner currently supports SCQ only, got {task_type!r}")


def _run_one(runner: FlashVStreamServiceRunner, request_path: Path, output_path: Path) -> str:
    request = json.loads(request_path.read_text(encoding="utf-8"))
    payload = runner.run(request)
    raw = json.dumps(payload, ensure_ascii=False)
    output_path.write_text(raw, encoding="utf-8")
    return raw


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--request")
    parser.add_argument("--output")
    parser.add_argument("--persistent", action="store_true")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--model-base", default=None)
    parser.add_argument("--stream-fps", type=float, default=1.0)
    parser.add_argument("--tick-seconds", type=float, default=5.0)
    parser.add_argument("--conv-mode", default="vicuna_v1")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--video-max-frames", type=int, default=1200)
    parser.add_argument("--relevance-threshold", type=float, default=0.6)
    parser.add_argument("--recent-window-frames", type=int, default=8)
    parser.add_argument("--rank-sweep-rotations", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--load-8bit", action="store_true")
    parser.add_argument("--load-4bit", action="store_true")
    args = parser.parse_args()

    runner = FlashVStreamServiceRunner(args)

    if args.persistent:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
                if message.get("quit"):
                    break
                result = _run_one(runner, Path(message["request"]), Path(message["output"]))
                print(json.dumps({"ok": True, "result": result}, ensure_ascii=False), flush=True)
            except Exception as exc:
                print(json.dumps({"ok": False, "error": repr(exc)}, ensure_ascii=False), flush=True)
        return

    if not args.request or not args.output:
        raise ValueError("--request and --output are required outside --persistent mode")
    _run_one(runner, Path(args.request), Path(args.output))


if __name__ == "__main__":
    main()
