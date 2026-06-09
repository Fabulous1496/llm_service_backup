import json
import math
import os
import re
from pathlib import Path
from typing import Dict, List, Optional


# =========================
# User-configurable knobs
# =========================
# Default video root. It should contain:
#   egolife_service_tf/egolife_service_tf_q1.mp4
#   teleego_service_tf/teleego_service_tf_q1.mp4
DEFAULT_VIDEO_ROOT = "/mnt/users/fengbailong-20250924/llm_service_timestamp/videos"
VIDEO_ROOT = Path(os.getenv("SERVICE_TF_VIDEO_ROOT", DEFAULT_VIDEO_ROOT))
TIMESTAMP_ROOT = Path(os.getenv("SERVICE_TF_TIMESTAMP_ROOT", "/mnt/users/fengbailong-20250924/Video_timestamp"))

# If you only run one task, you may set the complete video directory directly.
# If you run egolife and teleego together, do NOT set SERVICE_TF_VIDEO_DIR;
# use the task-specific doc_to_messages wrappers in the YAML files instead.
VIDEO_DIR_OVERRIDE = os.getenv("SERVICE_TF_VIDEO_DIR", "").strip()

# Preserve the original TF service-rate settings.
# The original TF code defaults to a 5s window. Override by env if needed:
#   export SERVICE_RATE_T_SECONDS=15
SERVICE_T_SECONDS = float(os.getenv("SERVICE_RATE_T_SECONDS", "5"))
SERVICE_RATE_DECAY = os.getenv("SERVICE_RATE_DECAY", "linear").lower()  # linear | step | exp
SERVICE_RATE_DECAY_K = float(os.getenv("SERVICE_RATE_DECAY_K", "5.0"))

VIDEO_EXTS = [".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"]

TIME_RE = re.compile(r"(\d{1,2})[:：](\d{2})[:：](\d{2})(?:[\.,，](\d{1,3}))?")
CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.I)
BOOL_RE = re.compile(r"\b(true|false)\b", re.I)


def _normalize_time_str(s: str) -> str:
    return str(s).strip().replace("：", ":").replace("，", ",").replace("．", ".")


def _parse_time_to_seconds(s: Optional[str]) -> Optional[float]:
    if s is None:
        return None

    s = _normalize_time_str(s)
    m = TIME_RE.fullmatch(s)

    if not m:
        return None

    hh, mm, ss, ms = m.groups()
    total = int(hh) * 3600 + int(mm) * 60 + int(ss)

    if ms is not None:
        if len(ms) == 1:
            total += int(ms) / 10.0
        elif len(ms) == 2:
            total += int(ms) / 100.0
        else:
            total += int(ms[:3]) / 1000.0

    return float(total)


def _seconds_to_hhmmss(x: Optional[float]) -> Optional[str]:
    if x is None:
        return None

    x = max(0.0, float(x))
    hh = int(x // 3600)
    mm = int((x % 3600) // 60)
    ss = x - hh * 3600 - mm * 60

    if abs(ss - round(ss)) < 1e-9:
        return f"{hh:02d}:{mm:02d}:{int(round(ss)):02d}"

    sec_int = int(ss)
    ms = int(round((ss - sec_int) * 1000))
    return f"{hh:02d}:{mm:02d}:{sec_int:02d}.{ms:03d}"


def _parse_bool(value) -> Optional[bool]:
    if isinstance(value, bool):
        return value

    if value is None:
        return None

    text = str(value).strip().lower()

    if text == "true":
        return True

    if text == "false":
        return False

    return None


def _gold_answer(doc: dict) -> bool:
    """
    Preserve original TF gold logic, but parse string booleans more safely.
    """
    if "answer" in doc:
        parsed = _parse_bool(doc.get("answer"))
        if parsed is not None:
            return parsed
        return bool(doc.get("answer"))

    return str(doc.get("answer_text", "")).strip().lower() == "true"


def _gold_range(doc: dict):
    payload = doc.get("relative_seed_service_time_range") or doc.get("seed_service_time_range") or {}
    start = payload.get("start")
    end = payload.get("end")
    start_sec = _parse_time_to_seconds(start)
    end_sec = _parse_time_to_seconds(end)

    return {
        "start": start,
        "end": end,
        "start_seconds": start_sec,
        "end_seconds": end_sec,
        "eval_window_end_seconds": None if start_sec is None else start_sec + SERVICE_T_SECONDS,
        "eval_window_end": None if start_sec is None else _seconds_to_hhmmss(start_sec + SERVICE_T_SECONDS),
    }


def _infer_dataset_mode(doc: dict, forced_dataset_mode: Optional[str] = None) -> str:
    if forced_dataset_mode:
        mode = str(forced_dataset_mode).strip().lower()
        if mode in {"egolife", "teleego"}:
            return mode

    mode = str(doc.get("dataset_mode", "")).strip().lower()
    if mode in {"egolife", "teleego"}:
        return mode

    # Fallbacks for older JSONs without dataset_mode.
    for key in ["source", "video", "video_path", "merged_video"]:
        value = str(doc.get(key, "")).lower()
        if "teleego" in value:
            return "teleego"
        if "egolife" in value:
            return "egolife"

    env_mode = os.getenv("SERVICE_TF_DATASET_MODE", "").strip().lower()
    if env_mode in {"egolife", "teleego"}:
        return env_mode

    return "egolife"


def _video_dir_for_doc(doc: dict, forced_dataset_mode: Optional[str] = None) -> Path:
    if VIDEO_DIR_OVERRIDE:
        return Path(VIDEO_DIR_OVERRIDE)

    dataset_mode = _infer_dataset_mode(doc, forced_dataset_mode=forced_dataset_mode)
    return VIDEO_ROOT / f"{dataset_mode}_service_tf"


def _find_matches(video_dir: Path, patterns: List[str]) -> List[Path]:
    matches = []
    seen = set()

    for pattern in patterns:
        for p in video_dir.rglob(pattern):
            if not p.is_file():
                continue

            if p.suffix.lower() not in VIDEO_EXTS:
                continue

            rp = str(p.resolve())
            if rp in seen:
                continue

            seen.add(rp)
            matches.append(p)

    return matches


def _resolve_video_path(doc: dict, forced_dataset_mode: Optional[str] = None) -> Path:
    """
    Resolve the video path.

    New JSONs can omit video_paths / merged_video. In that case this uses:
      SERVICE_TF_VIDEO_ROOT/{egolife|teleego}_service_tf/{category}_q{id}.mp4

    For backwards compatibility, existing explicit video path fields are used first.
    """
    for key in ["timestamped_video_path", "merged_video", "video_path", "video"]:
        value = doc.get(key)
        if value:
            p = Path(str(value))
            if p.exists():
                return p
            if not p.is_absolute():
                timestamped_path = TIMESTAMP_ROOT / p
                if timestamped_path.exists():
                    return timestamped_path

    video_dir = _video_dir_for_doc(doc, forced_dataset_mode=forced_dataset_mode)

    if not video_dir.exists():
        raise FileNotFoundError(
            f"Video directory does not exist: {video_dir}\n"
            f"Please set SERVICE_TF_VIDEO_ROOT or SERVICE_TF_VIDEO_DIR correctly."
        )

    qid = doc.get("id")
    source_stem = Path(str(doc.get("source", ""))).stem
    category = video_dir.name

    # 1. Exact match: egolife_service_tf_q1.mp4 / teleego_service_tf_q1.mp4
    if qid is not None:
        for ext in VIDEO_EXTS:
            exact = video_dir / f"{category}_q{qid}{ext}"
            if exact.exists():
                return exact

    # 2. Fuzzy q{id} match.
    if qid is not None:
        patterns = [f"*q{qid}*{ext}" for ext in VIDEO_EXTS]
        matches = _find_matches(video_dir, patterns)
        if matches:
            return sorted(matches, key=lambda p: (len(p.name), p.name))[0]

    # 3. Match by source stem.
    if source_stem:
        patterns = [f"*{source_stem}*{ext}" for ext in VIDEO_EXTS]
        matches = _find_matches(video_dir, patterns)
        if matches:
            return sorted(matches, key=lambda p: (len(p.name), p.name))[0]

    # 4. Last-resort id match.
    if qid is not None:
        patterns = [f"*{qid}*{ext}" for ext in VIDEO_EXTS]
        matches = _find_matches(video_dir, patterns)
        if matches:
            return sorted(matches, key=lambda p: (len(p.name), p.name))[0]

    raise FileNotFoundError(
        f"Could not resolve video for item id={qid}, source={doc.get('source')} under {video_dir}"
    )


def _build_prompt(doc: dict, lmms_eval_specific_kwargs=None) -> str:
    question = str(doc.get("question", "")).strip()
    claim = doc.get("claim", {}) or {}
    event_type = str(claim.get("event_type", "")).strip()
    service = str(claim.get("service", "")).strip()

    pre_prompt = ""
    post_prompt = ""

    if isinstance(lmms_eval_specific_kwargs, dict):
        pre_prompt = lmms_eval_specific_kwargs.get("pre_prompt", "") or ""
        post_prompt = lmms_eval_specific_kwargs.get("post_prompt", "") or ""

    timestamp_note = ""
    if doc.get("timestamped_video_path"):
        timestamp_note = """\nImportant timestamp information:
- This video has a visible overlay in the bottom-right corner, formatted like "Time: HH:MM:SS".
- The overlay time is the relative time from the start of this clipped video.
- If the claimed service event is True, use the visible overlay time to locate the best moment when the service should be given.
- The returned "time" must use the overlay's relative time scale, not the original long-video or subtitle timestamp.
- If the claim sounds plausible but the timestamped visual evidence does not support it, answer false.
"""

    core_prompt = f"""You are given a timestamped video clip and a claimed service event.
{timestamp_note}

Question:
{question}

Claim:
- Event type: {event_type}
- Service: {service}

Task:
1. Decide whether the claimed service event matches this video clip.
2. If the answer is True, also predict the single best relative time from the START of the video when that service should be given.
3. If the answer is False, do not provide a time.

Decision rules:
- Use the video as the primary evidence.
- Judge whether the claimed service is actually appropriate for the visible scene.
- Do not answer True just because the service sounds generally reasonable.
- The time must be relative to the start of the provided video clip, not the original long video or subtitle file. Use the visible timestamp overlay as the reference.
- The time format must be HH:MM:SS, for example 00:02:32.

Output rules:
- Return JSON only.
- Do not output markdown.
- Do not output explanations.
- Do not output any text before or after the JSON.
- If True, return exactly:
  {{"answer": true, "time": "00:00:24"}}
- If False, return exactly:
  {{"answer": false}}
- Use JSON boolean true/false, not strings.

Final JSON:
"""

    return f"{pre_prompt}{core_prompt}{post_prompt}"


def llm_service_tf_doc_to_text(doc: dict, lmms_eval_specific_kwargs=None) -> str:
    """
    Legacy/simple model fallback.
    Chat models should use llm_service_tf_doc_to_messages or task-specific wrappers.
    """
    return _build_prompt(doc, lmms_eval_specific_kwargs)


def llm_service_tf_doc_to_visual(doc: dict):
    """
    Legacy/simple model fallback with automatic dataset_mode inference.
    """
    return [str(_resolve_video_path(doc))]


def llm_service_tf_doc_to_messages(doc: dict, lmms_eval_specific_kwargs=None):
    """
    Generic chat-mode entry. It infers dataset_mode from doc fields.
    """
    video_path = str(_resolve_video_path(doc))
    prompt = _build_prompt(doc, lmms_eval_specific_kwargs)

    return [
        {
            "role": "user",
            "content": [
                {"type": "video", "url": video_path},
                {"type": "text", "text": prompt},
            ],
        }
    ]


def llm_service_tf_egolife_doc_to_visual(doc: dict):
    return [str(_resolve_video_path(doc, forced_dataset_mode="egolife"))]


def llm_service_tf_egolife_doc_to_messages(doc: dict, lmms_eval_specific_kwargs=None):
    video_path = str(_resolve_video_path(doc, forced_dataset_mode="egolife"))
    prompt = _build_prompt(doc, lmms_eval_specific_kwargs)

    return [
        {
            "role": "user",
            "content": [
                {"type": "video", "url": video_path},
                {"type": "text", "text": prompt},
            ],
        }
    ]


def llm_service_tf_teleego_doc_to_visual(doc: dict):
    return [str(_resolve_video_path(doc, forced_dataset_mode="teleego"))]


def llm_service_tf_teleego_doc_to_messages(doc: dict, lmms_eval_specific_kwargs=None):
    video_path = str(_resolve_video_path(doc, forced_dataset_mode="teleego"))
    prompt = _build_prompt(doc, lmms_eval_specific_kwargs)

    return [
        {
            "role": "user",
            "content": [
                {"type": "video", "url": video_path},
                {"type": "text", "text": prompt},
            ],
        }
    ]


def llm_service_tf_doc_to_target(doc: dict, *_args, **_kwargs) -> str:
    gold = _gold_answer(doc)

    if gold:
        gold_range = _gold_range(doc)
        payload = {
            "answer": True,
            "gold_window_start": gold_range.get("start"),
            "gold_window_end": gold_range.get("end"),
            "eval_window_end": gold_range.get("eval_window_end"),
        }
    else:
        payload = {"answer": False}

    return json.dumps(payload, ensure_ascii=False)


def _strip_code_fences(text: str) -> str:
    text = str(text).strip()
    return CODE_FENCE_RE.sub("", text).strip()


def _extract_json_candidate(text: str) -> str:
    text = _strip_code_fences(text)

    l = text.find("{")
    r = text.rfind("}")
    if l != -1 and r != -1 and l < r:
        return text[l : r + 1]

    l = text.find("[")
    r = text.rfind("]")
    if l != -1 and r != -1 and l < r:
        return text[l : r + 1]

    return text


def _load_prediction_json(raw_text: str):
    candidate = _extract_json_candidate(raw_text)

    try:
        return json.loads(candidate)
    except Exception:
        return None


def _parse_prediction(raw_text: str) -> dict:
    obj = _load_prediction_json(raw_text)

    if isinstance(obj, list) and obj:
        obj = obj[0]

    pred_answer = None
    pred_time = None

    if isinstance(obj, dict):
        pred_answer = _parse_bool(
            obj.get("answer", obj.get("label", obj.get("prediction")))
        )
        pred_time = (
            obj.get("time")
            or obj.get("timestamp")
            or obj.get("relative_time")
            or obj.get("service_time")
        )

    if pred_answer is None:
        m = BOOL_RE.search(str(raw_text))
        if m:
            pred_answer = m.group(1).lower() == "true"

    pred_time_norm = _normalize_time_str(pred_time) if pred_time is not None else None
    pred_time_sec = _parse_time_to_seconds(pred_time_norm) if pred_time_norm is not None else None

    return {
        "answer": pred_answer,
        "time": pred_time_norm,
        "time_seconds": pred_time_sec,
    }


def _f1(pred_set: set, gold_set: set) -> float:
    if not pred_set and not gold_set:
        return 1.0

    if not pred_set or not gold_set:
        return 0.0

    tp = len(pred_set & gold_set)
    precision = tp / len(pred_set) if pred_set else 0.0
    recall = tp / len(gold_set) if gold_set else 0.0

    if precision + recall == 0:
        return 0.0

    return 2 * precision * recall / (precision + recall)


def _time_contribution_linear(delta_seconds: Optional[float], window_seconds: float) -> float:
    if delta_seconds is None:
        return 0.0
    if delta_seconds < 0:
        return 0.0
    if window_seconds <= 0:
        return 1.0 if abs(delta_seconds) < 1e-9 else 0.0
    if delta_seconds > window_seconds:
        return 0.0
    return max(0.0, 1.0 - delta_seconds / window_seconds)


def _time_contribution_plateau_linear(
    delta_seconds: Optional[float],
    full_score_seconds: float,
    decay_seconds: float,
) -> float:
    if delta_seconds is None:
        return 0.0
    if delta_seconds < 0:
        return 0.0
    if delta_seconds <= full_score_seconds:
        return 1.0
    if decay_seconds <= 0:
        return 0.0
    over = delta_seconds - full_score_seconds
    if over > decay_seconds:
        return 0.0
    return max(0.0, 1.0 - over / decay_seconds)


def _service_rate_variants(delta_seconds: Optional[float]) -> Dict[str, float]:
    return {
        "service_rate_30s_linear": _time_contribution_linear(delta_seconds, 30.0),
        "service_rate_45s_linear": _time_contribution_linear(delta_seconds, 45.0),
        "service_rate_10s_full_20s_linear": _time_contribution_plateau_linear(delta_seconds, 10.0, 20.0),
        "service_rate_15s_full_30s_linear": _time_contribution_plateau_linear(delta_seconds, 15.0, 30.0),
    }


def _time_contribution(delta_seconds: Optional[float]) -> float:
    """
    Preserve the original TF service-rate decay logic:
      linear | step | exp

    Important one-sided rule:
      pred_time < gold_start_time => delta < 0 => 0
    """
    if delta_seconds is None:
        return 0.0

    if delta_seconds < 0:
        return 0.0

    if SERVICE_T_SECONDS < 0:
        return 0.0

    if SERVICE_T_SECONDS == 0:
        return 1.0 if abs(delta_seconds) < 1e-9 else 0.0

    if delta_seconds > SERVICE_T_SECONDS:
        return 0.0

    if SERVICE_RATE_DECAY == "step":
        return 1.0

    if SERVICE_RATE_DECAY == "exp":
        return math.exp(-SERVICE_RATE_DECAY_K * delta_seconds / SERVICE_T_SECONDS)

    return max(0.0, 1.0 - delta_seconds / SERVICE_T_SECONDS)


def llm_service_tf_process_results(doc: dict, results):
    """
    Preserve original TF metrics:
      em / acc / f1 / service_rate

    service_rate is only meaningful for gold=True samples.
    For gold=False samples, return NaN and skip them during aggregation.
    """
    raw_output = results[0] if isinstance(results, list) and len(results) > 0 else str(results)
    gold = _gold_answer(doc)
    pred = _parse_prediction(raw_output)

    pred_answer = pred.get("answer")
    gold_set = {"True"} if gold else {"False"}
    pred_set = {"True"} if pred_answer is True else ({"False"} if pred_answer is False else set())

    em = 1.0 if pred_set == gold_set else 0.0
    acc = 1.0 if pred_answer is not None and pred_answer == gold else 0.0
    f1 = _f1(pred_set, gold_set)

    if gold and pred_answer is True:
        gold_range = _gold_range(doc)
        pred_time_sec = pred.get("time_seconds")
        gold_start_sec = gold_range.get("start_seconds")
        delta = None

        if pred_time_sec is not None and gold_start_sec is not None:
            delta = pred_time_sec - gold_start_sec

        service_rate = _time_contribution(delta)
        service_rate_variants = _service_rate_variants(delta)
    else:
        service_rate = float("nan")
        service_rate_variants = {
            "service_rate_30s_linear": float("nan"),
            "service_rate_45s_linear": float("nan"),
            "service_rate_10s_full_20s_linear": float("nan"),
            "service_rate_15s_full_30s_linear": float("nan"),
        }

    return {
        "em": em,
        "acc": acc,
        "f1": f1,
        "service_rate": service_rate,
        **service_rate_variants,
    }


def llm_service_tf_aggregate_results(items):
    valid_scores = []

    for item in items:
        try:
            x = float(item)
        except Exception:
            continue

        if math.isnan(x):
            continue

        valid_scores.append(x)

    if not valid_scores:
        return 0.0

    return sum(valid_scores) / len(valid_scores)


def llm_service_tf_aggregate_service_rate(items):
    return llm_service_tf_aggregate_results(items)
