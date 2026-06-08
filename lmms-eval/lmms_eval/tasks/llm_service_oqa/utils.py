import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

# =========================
# User-configurable knobs
# =========================
# 默认视频根目录：
# 下面应包含：
#   egolife_service_oqa/egolife_service_oqa_q1.mp4
#   teleego_service_oqa/teleego_service_oqa_q1.mp4
DEFAULT_VIDEO_ROOT = "/mnt/users/fengbailong-20250924/llm-service/videos"
VIDEO_ROOT = Path(os.getenv("SERVICE_OQA_VIDEO_ROOT", os.getenv("SERVICE_VIDEO_ROOT", DEFAULT_VIDEO_ROOT)))

# 如果只跑单个任务，也可以指定完整视频目录。
# 注意：如果要同时跑 egolife 和 teleego，不要设置 SERVICE_OQA_VIDEO_DIR。
VIDEO_DIR_OVERRIDE = os.getenv("SERVICE_OQA_VIDEO_DIR", "").strip()
DATASET_MODE_OVERRIDE = os.getenv("SERVICE_OQA_DATASET_MODE", "").strip().lower()

SERVICE_T_SECONDS = float(os.getenv("SERVICE_RATE_T_SECONDS", "15"))
SERVICE_RATE_DECAY = os.getenv("SERVICE_RATE_DECAY", "linear").lower()  # linear | step | exp
SERVICE_RATE_DECAY_K = float(os.getenv("SERVICE_RATE_DECAY_K", "5.0"))

VIDEO_EXTS = [".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"]
CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.I | re.M)

# -----------------------------------------------------------------------------
# DMXAPI judge configuration: OpenAI-compatible chat completions
# -----------------------------------------------------------------------------
DMXAPI_BASE_URL = os.getenv("DMXAPI_BASE_URL", "https://www.dmxapi.cn/v1").rstrip("/")
DMXAPI_CHAT_COMPLETIONS_URL = os.getenv(
    "DMXAPI_CHAT_COMPLETIONS_URL",
    f"{DMXAPI_BASE_URL}/chat/completions",
)
DMXAPI_API_KEY = os.getenv("DMXAPI_API_KEY", os.getenv("LLM_JUDGE_API_KEY", ""))
DMXAPI_AUTH_SCHEME = os.getenv("DMXAPI_AUTH_SCHEME", "Bearer")  # set to empty string if your DMX account expects raw sk-xxx

LLM_JUDGE_MODEL = os.getenv("LLM_JUDGE_MODEL", "deepseek-v4-pro-guan")
LLM_JUDGE_TEMPERATURE = float(os.getenv("LLM_JUDGE_TEMPERATURE", "0"))
LLM_JUDGE_MAX_TOKENS = int(os.getenv("LLM_JUDGE_MAX_TOKENS", "512"))
LLM_JUDGE_TOP_P = os.getenv("LLM_JUDGE_TOP_P", "")
LLM_JUDGE_TOP_P = float(LLM_JUDGE_TOP_P) if LLM_JUDGE_TOP_P else None
LLM_JUDGE_TIMEOUT = int(os.getenv("LLM_JUDGE_TIMEOUT", "120"))
LLM_JUDGE_NUM_RETRIES = int(os.getenv("LLM_JUDGE_NUM_RETRIES", "3"))
LLM_JUDGE_RETRY_DELAY = float(os.getenv("LLM_JUDGE_RETRY_DELAY", "2"))

# If judge service is temporarily unavailable, set this to 1 so evaluation still runs.
LLM_JUDGE_FAIL_SOFT = os.getenv("LLM_JUDGE_FAIL_SOFT", "0") == "1"


# -----------------------------------------------------------------------------
# Video resolving
# -----------------------------------------------------------------------------
def _video_dir_for_doc(doc: dict) -> Path:
    """根据 dataset_mode 自动选择 OQA 视频目录。

    dataset_mode = egolife
      -> VIDEO_ROOT / egolife_service_oqa

    dataset_mode = teleego
      -> VIDEO_ROOT / teleego_service_oqa

    SERVICE_OQA_VIDEO_DIR 优先级最高，用于只跑单个任务时覆盖完整视频目录。
    """
    if VIDEO_DIR_OVERRIDE:
        return Path(VIDEO_DIR_OVERRIDE)

    dataset_mode = DATASET_MODE_OVERRIDE or str(doc.get("dataset_mode", "")).strip().lower()
    if dataset_mode in {"egolife", "teleego"}:
        return VIDEO_ROOT / f"{dataset_mode}_service_oqa"

    return VIDEO_ROOT / "egolife_service_oqa"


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


def _resolve_video_path(doc: dict) -> Path:
    """按 SCQ 同款逻辑解析视频路径。

    优先使用 doc 中已有路径字段；否则根据 dataset_mode + id 定位：
      egolife_service_oqa_q{id}.mp4
      teleego_service_oqa_q{id}.mp4
    """
    for key in ["merged_video", "video_path", "video"]:
        value = doc.get(key)
        if value:
            p = Path(str(value))
            if p.exists():
                return p

    video_dir = _video_dir_for_doc(doc)

    if not video_dir.exists():
        raise FileNotFoundError(
            f"Video directory does not exist: {video_dir}\n"
            f"Please set SERVICE_OQA_VIDEO_ROOT or SERVICE_OQA_VIDEO_DIR correctly."
        )

    qid = doc.get("id")
    source_stem = Path(str(doc.get("source", ""))).stem
    category = video_dir.name

    # 1. 精确匹配：egolife_service_oqa_q1.mp4 / teleego_service_oqa_q1.mp4
    if qid is not None:
        for ext in VIDEO_EXTS:
            exact = video_dir / f"{category}_q{qid}{ext}"
            if exact.exists():
                return exact

    # 2. 模糊匹配：*q1*.mp4
    if qid is not None:
        matches = _find_matches(video_dir, [f"*q{qid}*{ext}" for ext in VIDEO_EXTS])
        if matches:
            return sorted(matches, key=lambda p: (len(p.name), p.name))[0]

    # 3. 根据 source 匹配
    if source_stem:
        matches = _find_matches(video_dir, [f"*{source_stem}*{ext}" for ext in VIDEO_EXTS])
        if matches:
            return sorted(matches, key=lambda p: (len(p.name), p.name))[0]

    # 4. 最后再用 id 兜底
    if qid is not None:
        matches = _find_matches(video_dir, [f"*{qid}*{ext}" for ext in VIDEO_EXTS])
        if matches:
            return sorted(matches, key=lambda p: (len(p.name), p.name))[0]

    raise FileNotFoundError(
        f"Could not resolve video for item id={qid}, source={doc.get('source')} under {video_dir}"
    )


# -----------------------------------------------------------------------------
# Prompt / chat messages
# -----------------------------------------------------------------------------
def _build_prompt(doc: dict, lmms_eval_specific_kwargs=None) -> str:
    question = str(doc.get("question", "")).strip()

    pre_prompt = ""
    post_prompt = ""
    if isinstance(lmms_eval_specific_kwargs, dict):
        pre_prompt = lmms_eval_specific_kwargs.get("pre_prompt", "") or ""
        post_prompt = lmms_eval_specific_kwargs.get("post_prompt", "") or ""

    core_prompt = f"""Watch the video and answer the following open-ended service extraction task.

Question:
{question}

You need to extract every service event that is fully visible in this clip.

Output rules:
- Return JSON only. Do not output markdown or explanation.
- Return a JSON array.
- Each item must contain exactly these keys:
  - start_time
  - end_time
  - event_type
  - service
- Use hh:mm:ss format for start_time and end_time.
- event_type must be one of: Do, Plan, Find.
- service should be a concise natural-language description of the service need/action.
- Only include events grounded in the video. Do not invent events.
- If no valid service event is visible, return [].
"""
    return f"{pre_prompt}{core_prompt}{post_prompt}"


def llm_service_oqa_doc_to_text(doc: dict, lmms_eval_specific_kwargs=None) -> str:
    """Legacy/simple-model fallback."""
    return _build_prompt(doc, lmms_eval_specific_kwargs)


def llm_service_oqa_doc_to_visual(doc: dict):
    """Legacy/simple-model fallback."""
    return [str(_resolve_video_path(doc))]


def llm_service_oqa_doc_to_messages(doc: dict, lmms_eval_specific_kwargs=None):
    """Chat-model input for lmms-eval v0.4+.

    The message format follows lmms-eval ChatMessages:
      - video block: {"type": "video", "url": video_path}
      - text block:  {"type": "text",  "text": prompt}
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


def llm_service_oqa_doc_to_target(doc: dict, *_args, **_kwargs) -> str:
    return json.dumps(doc.get("answer", []), ensure_ascii=False)


# -----------------------------------------------------------------------------
# Parsing / normalization
# -----------------------------------------------------------------------------
def _strip_code_fences(text: str) -> str:
    return CODE_FENCE_RE.sub("", str(text).strip()).strip()


def _extract_json_text(text: str) -> str:
    """Extract the first plausible JSON array/object from a messy model output."""
    text = _strip_code_fences(text)
    if not text:
        return "[]"

    # Prefer array because the task requires a JSON array.
    start = text.find("[")
    end = text.rfind("]")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]

    return text


def _safe_json_loads(text: str) -> Any:
    text = _extract_json_text(text)
    try:
        return json.loads(text)
    except Exception:
        # Common repair for trailing comma.
        repaired = re.sub(r",\s*([}\]])", r"\1", text)
        return json.loads(repaired)


def _as_event_list(x: Any) -> List[dict]:
    if x is None:
        return []
    if isinstance(x, list):
        return [i for i in x if isinstance(i, dict)]
    if isinstance(x, dict):
        for key in ("answer", "events", "result", "results", "prediction", "predictions"):
            if isinstance(x.get(key), list):
                return [i for i in x[key] if isinstance(i, dict)]
        return [x]
    return []


def _parse_prediction(raw_prediction: str) -> List[dict]:
    try:
        return _as_event_list(_safe_json_loads(raw_prediction))
    except Exception:
        return []


def _parse_reference(doc: dict) -> List[dict]:
    return _as_event_list(doc.get("answer", []))


def _clean_text(s: Any) -> str:
    s = str(s or "").strip().lower()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[\u3000\t\r\n]+", " ", s)
    s = re.sub(r"^[\-–—:：,，.。;；\s]+|[\-–—:：,，.。;；\s]+$", "", s)
    return s


def _canonical_event_type(s: Any) -> str:
    s = _clean_text(s)
    if s in {"do", "action", "execute", "doing"}:
        return "do"
    if s in {"plan", "planning"}:
        return "plan"
    if s in {"find", "search", "look for", "locate"}:
        return "find"
    return s


def _time_to_seconds(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)

    s = str(value).strip()
    if not s:
        return None
    s = s.replace(",", ".")

    # hh:mm:ss(.ms), mm:ss(.ms), or ss(.ms)
    parts = s.split(":")
    try:
        if len(parts) == 3:
            h = float(parts[0])
            m = float(parts[1])
            sec = float(parts[2])
            return h * 3600 + m * 60 + sec
        if len(parts) == 2:
            m = float(parts[0])
            sec = float(parts[1])
            return m * 60 + sec
        if len(parts) == 1:
            return float(parts[0])
    except Exception:
        return None
    return None


def _seconds_to_hhmmss(sec: Optional[float]) -> str:
    if sec is None or not math.isfinite(sec):
        return ""
    sec = max(0, int(round(sec)))
    h = sec // 3600
    m = (sec % 3600) // 60
    s = sec % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def _get_first(d: dict, keys: List[str], default: Any = None) -> Any:
    for k in keys:
        if k in d and d[k] not in (None, ""):
            return d[k]
    return default


def _normalize_event(e: dict) -> dict:
    start_raw = _get_first(e, ["start_time", "start", "begin_time", "begin", "st", "time_start"])
    end_raw = _get_first(e, ["end_time", "end", "finish_time", "finish", "et", "time_end"])

    # Some models produce a single time range field such as "00:00:01-00:00:05".
    if (start_raw is None or end_raw is None) and "time" in e:
        time_str = str(e.get("time", ""))
        m = re.split(r"\s*(?:-|–|—|to|~|至)\s*", time_str, maxsplit=1)
        if len(m) == 2:
            start_raw = start_raw or m[0]
            end_raw = end_raw or m[1]
        else:
            start_raw = start_raw or time_str
            end_raw = end_raw or time_str

    start_sec = _time_to_seconds(start_raw)
    end_sec = _time_to_seconds(end_raw)
    if start_sec is not None and end_sec is not None and end_sec < start_sec:
        start_sec, end_sec = end_sec, start_sec

    return {
        "start_time": _seconds_to_hhmmss(start_sec),
        "end_time": _seconds_to_hhmmss(end_sec),
        "start_sec": start_sec,
        "end_sec": end_sec,
        "event_type": _canonical_event_type(_get_first(e, ["event_type", "type", "event", "action_type"], "")),
        "service": _clean_text(_get_first(e, ["service", "content", "description", "answer", "text"], "")),
    }


def _normalize_events(events: List[dict]) -> List[dict]:
    normed = [_normalize_event(e) for e in events]
    # Remove fully empty malformed events.
    normed = [e for e in normed if e["event_type"] or e["service"] or e["start_time"] or e["end_time"]]
    return normed


def _event_signature(e: dict) -> Tuple[str, str, str, str]:
    return (e.get("start_time", ""), e.get("end_time", ""), e.get("event_type", ""), e.get("service", ""))


def _exact_match(pred_events: List[dict], gold_events: List[dict]) -> float:
    pred_sig = [_event_signature(e) for e in pred_events]
    gold_sig = [_event_signature(e) for e in gold_events]
    return 1.0 if pred_sig == gold_sig else 0.0


def _token_f1(a: str, b: str) -> float:
    a_tokens = [t for t in re.split(r"\W+", _clean_text(a)) if t]
    b_tokens = [t for t in re.split(r"\W+", _clean_text(b)) if t]
    if not a_tokens and not b_tokens:
        return 1.0
    if not a_tokens or not b_tokens:
        return 0.0
    common = 0
    b_counts: Dict[str, int] = {}
    for t in b_tokens:
        b_counts[t] = b_counts.get(t, 0) + 1
    for t in a_tokens:
        if b_counts.get(t, 0) > 0:
            common += 1
            b_counts[t] -= 1
    if common == 0:
        return 0.0
    precision = common / len(a_tokens)
    recall = common / len(b_tokens)
    return 2 * precision * recall / (precision + recall)


def _time_decay_score(error_seconds: Optional[float]) -> float:
    """SCQ-style signed timeliness contribution in [0, 1].

    error_seconds must be pred_time - gold_time.

    Rules:
    1. Missing time -> 0.
    2. Prediction earlier than the reference time -> 0.
    3. Prediction later than the configured window -> 0.
    4. Within the window, apply one of: linear | step | exp.

    Default: 15s + linear decay.
    """
    if error_seconds is None:
        return 0.0

    delta_seconds = float(error_seconds)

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


def _event_time_score(pred: dict, gold: dict) -> float:
    scores = []
    if pred.get("start_sec") is not None and gold.get("start_sec") is not None:
        scores.append(_time_decay_score(pred["start_sec"] - gold["start_sec"]))
    if pred.get("end_sec") is not None and gold.get("end_sec") is not None:
        scores.append(_time_decay_score(pred["end_sec"] - gold["end_sec"]))

    # If one side has no usable start/end, fall back to midpoint if possible.
    if not scores:
        pred_mid = _midpoint(pred)
        gold_mid = _midpoint(gold)
        if pred_mid is not None and gold_mid is not None:
            scores.append(_time_decay_score(pred_mid - gold_mid))

    return sum(scores) / len(scores) if scores else 0.0


def _midpoint(e: dict) -> Optional[float]:
    st = e.get("start_sec")
    et = e.get("end_sec")
    if st is not None and et is not None:
        return (st + et) / 2.0
    if st is not None:
        return st
    if et is not None:
        return et
    return None


def _event_content_score(pred: dict, gold: dict) -> float:
    type_score = 1.0 if pred.get("event_type") == gold.get("event_type") else 0.0
    service_score = _token_f1(pred.get("service", ""), gold.get("service", ""))

    # Service text is more important than the coarse type label.
    return 0.25 * type_score + 0.75 * service_score


def _event_match_score(pred: dict, gold: dict) -> float:
    content_score = _event_content_score(pred, gold)
    time_score = _event_time_score(pred, gold)
    return 0.65 * content_score + 0.35 * time_score


def _greedy_match(pred_events: List[dict], gold_events: List[dict]) -> List[Tuple[int, int, float]]:
    pairs = []
    for gi, gold in enumerate(gold_events):
        for pi, pred in enumerate(pred_events):
            score = _event_match_score(pred, gold)
            pairs.append((gi, pi, score))
    pairs.sort(key=lambda x: x[2], reverse=True)

    used_gold = set()
    used_pred = set()
    chosen = []
    for gi, pi, score in pairs:
        if score <= 0:
            break
        if gi in used_gold or pi in used_pred:
            continue
        used_gold.add(gi)
        used_pred.add(pi)
        chosen.append((gi, pi, score))
    return chosen


def _acc_score(pred_events: List[dict], gold_events: List[dict]) -> float:
    """Event-level accuracy/recall over gold events.

    A gold event is counted as correct when the best unused prediction has reasonable
    semantic/type overlap and a non-zero 15s-linear time score.
    """
    if not gold_events:
        return 1.0 if not pred_events else 0.0

    matches = _greedy_match(pred_events, gold_events)
    correct = 0
    for gi, pi, _score in matches:
        content_ok = _event_content_score(pred_events[pi], gold_events[gi]) >= 0.60
        time_ok = _event_time_score(pred_events[pi], gold_events[gi]) > 0.0
        if content_ok and time_ok:
            correct += 1
    return correct / len(gold_events)


def _event_time_point(e: dict) -> Optional[float]:
    """Return the single time point used for timeliness scoring.

    Priority:
    1. midpoint(start_time, end_time) when both exist;
    2. start_time when only start exists;
    3. end_time when only end exists.

    This matches the user requirement that timeliness is computed from the
    answer time point, while still supporting the current OQA schema that
    stores start/end times.
    """
    st = e.get("start_sec")
    et = e.get("end_sec")
    if st is not None and et is not None:
        return (st + et) / 2.0
    if st is not None:
        return st
    if et is not None:
        return et
    return None


def _timeliness_score(pred_events: List[dict], gold_events: List[dict]) -> float:
    """Timeliness metric in [0, 1].

    For each reference event, use its answer time point and find the best
    unused predicted answer time point. The score for that pair follows the
    user-confirmed 15s one-sided linear decay rule:

        if pred_time < gold_time:
            score = 0
        else:
            score = max(0, 1 - (pred_time - gold_time) / 15)

    In other words, predictions before the actual/reference time receive no
    timeliness credit. Multiple events are averaged over gold events. Extra
    predicted events are not directly penalized here because hallucination/content
    quality is handled by the LLM judge score.
    """
    if not gold_events:
        return 1.0 if not pred_events else 0.0

    gold_points = [_event_time_point(e) for e in gold_events]
    pred_points = [_event_time_point(e) for e in pred_events]

    # Keep only events that have usable time points.
    gold_indexed = [(i, t) for i, t in enumerate(gold_points) if t is not None]
    pred_indexed = [(i, t) for i, t in enumerate(pred_points) if t is not None]

    if not gold_indexed:
        # There are reference events but no reference time information.
        # Timeliness cannot be credited safely.
        return 0.0
    if not pred_indexed:
        return 0.0

    pairs: List[Tuple[int, int, float]] = []
    for gi, gt in gold_indexed:
        for pi, pt in pred_indexed:
            pairs.append((gi, pi, _time_decay_score(pt - gt)))
    pairs.sort(key=lambda x: x[2], reverse=True)

    used_gold = set()
    used_pred = set()
    total = 0.0
    for gi, pi, score in pairs:
        if gi in used_gold or pi in used_pred:
            continue
        used_gold.add(gi)
        used_pred.add(pi)
        total += score

    # Average by all gold events so missing predictions receive 0.
    return max(0.0, min(1.0, total / len(gold_events)))


# -----------------------------------------------------------------------------
# LLM judge via DMXAPI, score range 0-10
# -----------------------------------------------------------------------------
def _build_judge_messages(doc: dict, raw_prediction: str):
    reference_answer = json.dumps(doc.get("answer", []), ensure_ascii=False, indent=2)
    question = str(doc.get("question", "")).strip()

    system_prompt = (
        "You are a strict but fair evaluator for video service-event extraction. "
        "You only grade the prediction against the given reference answer. "
        "Return valid JSON only."
    )

    user_prompt = f"""Evaluate the model prediction for an open-ended video service extraction task.

Original task question:
{question}

The model should extract all service events fully visible in the clip.
Each event should contain:
- start_time
- end_time
- event_type: one of Do, Plan, Find
- service: concise description of the service need/action

Reference answer:
{reference_answer}

Model prediction:
{raw_prediction}

Scoring scale: 0 to 10.
This score measures semantic/service extraction quality. Timeliness is computed separately by code using a 15-second linear decay rule, so do not double-penalize time offsets unless the time makes the event impossible to align.

Use the following rubric:
- 10: All reference service events are covered, no hallucinated events, event_type and service are semantically correct.
- 8-9: Almost all events are correct; only minor wording differences or small harmless omissions.
- 6-7: Most key events are found, but there are noticeable missing events, extra events, event_type errors, or vague service descriptions.
- 4-5: Partial extraction; some correct services but many missing/incorrect details.
- 1-3: Very weak extraction; only small fragments match the reference.
- 0: No meaningful match, empty answer when reference is non-empty, or mostly hallucinated.

Important judging rules:
1. Judge semantic equivalence of service descriptions, not exact wording only.
2. Focus on event coverage, event_type correctness, service correctness, and hallucination penalties.
3. Use time fields only as weak evidence for aligning which event is which; the separate timeliness metric handles time accuracy.
4. Minor JSON formatting issues should not dominate if the content is clear.
5. If the reference is empty, score 10 only when the prediction has no valid service event.

Return JSON only in this format:
{{
  "score": 0,
  "reason": "brief explanation",
  "missed_events": [],
  "hallucinated_events": []
}}
"""
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def _auth_header_value() -> str:
    key = DMXAPI_API_KEY.strip()
    if not key:
        raise ValueError(
            "DMXAPI_API_KEY is not set. Please export DMXAPI_API_KEY=sk-... "
            "or LLM_JUDGE_API_KEY=sk-..."
        )
    if key.lower().startswith("bearer "):
        return key
    scheme = DMXAPI_AUTH_SCHEME.strip()
    if scheme:
        return f"{scheme} {key}"
    return key


def _call_dmxapi_chat(messages: List[dict]) -> str:
    payload: Dict[str, Any] = {
        "model": LLM_JUDGE_MODEL,
        "messages": messages,
        "temperature": LLM_JUDGE_TEMPERATURE,
        "max_tokens": LLM_JUDGE_MAX_TOKENS,
    }
    if LLM_JUDGE_TOP_P is not None:
        payload["top_p"] = LLM_JUDGE_TOP_P

    headers = {
        "Accept": "application/json",
        "Authorization": _auth_header_value(),
        "User-Agent": "DMXAPI/1.0.0 (https://www.dmxapi.cn)",
        "Content-Type": "application/json",
    }

    last_err: Optional[Exception] = None
    for attempt in range(max(1, LLM_JUDGE_NUM_RETRIES)):
        try:
            resp = requests.post(
                DMXAPI_CHAT_COMPLETIONS_URL,
                headers=headers,
                json=payload,
                timeout=LLM_JUDGE_TIMEOUT,
            )
            if resp.status_code >= 400:
                raise RuntimeError(f"DMXAPI HTTP {resp.status_code}: {resp.text[:1000]}")
            data = resp.json()
            return data["choices"][0]["message"]["content"]
        except Exception as e:
            last_err = e
            if attempt + 1 < max(1, LLM_JUDGE_NUM_RETRIES):
                time.sleep(LLM_JUDGE_RETRY_DELAY)

    raise RuntimeError(f"DMXAPI judge call failed after retries: {last_err}")


def _call_judge(doc: dict, raw_prediction: str) -> float:
    try:
        text = _call_dmxapi_chat(_build_judge_messages(doc, raw_prediction))
        text = _strip_code_fences(text)
        data = _safe_json_loads(text)
        score = float(data["score"])
        return max(0.0, min(10.0, score))
    except Exception:
        if LLM_JUDGE_FAIL_SOFT:
            return 0.0
        raise


# -----------------------------------------------------------------------------
# LMMS-Eval process_results and aggregations
# -----------------------------------------------------------------------------
def llm_service_oqa_process_results(doc: dict, results):
    raw_output = results[0] if isinstance(results, list) and len(results) > 0 else str(results)

    pred_events = _normalize_events(_parse_prediction(raw_output))
    gold_events = _normalize_events(_parse_reference(doc))

    # 1. Timeliness: [0, 1], SCQ-style one-sided decay; early predictions score 0.
    timeliness = _timeliness_score(pred_events, gold_events)

    # 2. LLM judge score: [0, 10].
    judge_score = _call_judge(doc, raw_output)

    # 3. service_rate: normalized judge score multiplied by timeliness.
    #    Range: [0, 1].
    service_rate = (judge_score / 10.0) * timeliness

    return {
        "timeliness": timeliness,
        "judge_score": judge_score,
        "service_rate": service_rate,
    }


def llm_service_oqa_aggregate_mean(items):
    vals = []
    for x in items:
        try:
            vals.append(float(x))
        except Exception:
            pass
    return sum(vals) / len(vals) if vals else 0.0
