import json
import math
import os
import re
from pathlib import Path
from typing import Dict, List, Optional


# =========================
# User-configurable knobs
# =========================
# 默认视频根目录：
# 下面应包含：
#   egolife_service_scq/egolife_service_scq_q1.mp4
#   teleego_service_scq/teleego_service_scq_q1.mp4
DEFAULT_VIDEO_ROOT = "/mnt/users/fengbailong-20250924/llm-service/videos"

VIDEO_ROOT = Path(os.getenv("SERVICE_SCQ_VIDEO_ROOT", DEFAULT_VIDEO_ROOT))
TIMESTAMP_ROOT = Path(os.getenv("SERVICE_SCQ_TIMESTAMP_ROOT", "/mnt/users/fengbailong-20250924/Video_timestamp"))

# 如果只跑单个任务，也可以指定完整视频目录。
# 注意：如果要同时跑 egolife 和 teleego，不要设置 SERVICE_SCQ_VIDEO_DIR。
VIDEO_DIR_OVERRIDE = os.getenv("SERVICE_SCQ_VIDEO_DIR", "").strip()

SERVICE_T_SECONDS = float(os.getenv("SERVICE_RATE_T_SECONDS", "15"))
SERVICE_RATE_DECAY = os.getenv("SERVICE_RATE_DECAY", "linear").lower()  # linear | step | exp
SERVICE_RATE_DECAY_K = float(os.getenv("SERVICE_RATE_DECAY_K", "5.0"))

VIDEO_EXTS = [".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"]

TIME_RE = re.compile(r"(\d{1,2})[:：](\d{2})[:：](\d{2})(?:[\.,，](\d{1,3}))?")
CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.I)
FALLBACK_PAIR_RE = re.compile(
    r"([A-Za-z])[^0-9A-Za-z]{0,20}(\d{1,2}[:：]\d{2}[:：]\d{2}(?:[\.,，]\d{1,3})?)"
)


def _normalize_time_str(s: str) -> str:
    return (
        str(s)
        .strip()
        .replace("：", ":")
        .replace("，", ",")
        .replace("．", ".")
    )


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


def _video_dir_for_doc(doc: dict) -> Path:
    """
    根据 dataset_mode 自动选择视频目录：

    dataset_mode = egolife
      -> VIDEO_ROOT / egolife_service_scq

    dataset_mode = teleego
      -> VIDEO_ROOT / teleego_service_scq
    """
    if VIDEO_DIR_OVERRIDE:
        return Path(VIDEO_DIR_OVERRIDE)

    dataset_mode = str(doc.get("dataset_mode", "")).strip().lower()

    if dataset_mode in {"egolife", "teleego"}:
        return VIDEO_ROOT / f"{dataset_mode}_service_scq"

    return VIDEO_ROOT / "egolife_service_scq"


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
    """
    当前新 QA JSON 可以不包含 video_paths / merged_video。
    主要根据 id + dataset_mode 找视频：

      egolife_service_scq_q{id}.mp4
      teleego_service_scq_q{id}.mp4

    为了兼容旧 JSON，如果 doc 里还有 merged_video/video_path/video，也会优先使用。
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

    video_dir = _video_dir_for_doc(doc)

    if not video_dir.exists():
        raise FileNotFoundError(
            f"Video directory does not exist: {video_dir}\n"
            f"Please set SERVICE_SCQ_VIDEO_ROOT or SERVICE_SCQ_VIDEO_DIR correctly."
        )

    qid = doc.get("id")
    source_stem = Path(str(doc.get("source", ""))).stem
    category = video_dir.name

    # 1. 精确匹配：egolife_service_scq_q1.mp4
    if qid is not None:
        for ext in VIDEO_EXTS:
            exact = video_dir / f"{category}_q{qid}{ext}"
            if exact.exists():
                return exact

    # 2. 模糊匹配：*q1*.mp4
    if qid is not None:
        patterns = [f"*q{qid}*{ext}" for ext in VIDEO_EXTS]
        matches = _find_matches(video_dir, patterns)
        if matches:
            return sorted(matches, key=lambda p: (len(p.name), p.name))[0]

    # 3. 根据 source 匹配
    if source_stem:
        patterns = [f"*{source_stem}*{ext}" for ext in VIDEO_EXTS]
        matches = _find_matches(video_dir, patterns)
        if matches:
            return sorted(matches, key=lambda p: (len(p.name), p.name))[0]

    # 4. 最后再用 id 兜底
    if qid is not None:
        patterns = [f"*{qid}*{ext}" for ext in VIDEO_EXTS]
        matches = _find_matches(video_dir, patterns)
        if matches:
            return sorted(matches, key=lambda p: (len(p.name), p.name))[0]

    raise FileNotFoundError(
        f"Could not resolve video for item id={qid}, source={doc.get('source')} under {video_dir}"
    )


def _extract_valid_letters(doc: dict) -> List[str]:
    choices = doc.get("choices", [])
    letters = []

    for i, choice in enumerate(choices):
        text = str(choice).strip()
        m = re.match(r"\s*([A-Z])\s*[\.:\)]", text, flags=re.I)

        if m:
            letters.append(m.group(1).upper())
        else:
            letters.append(chr(ord("A") + i))

    return letters


def _gold_letter(doc: dict) -> Optional[str]:
    valid_letters = _extract_valid_letters(doc)
    valid_set = set(valid_letters)

    if doc.get("gold_letter"):
        ch = str(doc["gold_letter"]).strip().upper()
        if ch in valid_set:
            return ch

    if doc.get("gold_canonical"):
        text = str(doc["gold_canonical"]).upper()
        for ch in text:
            if ch in valid_set:
                return ch

    return None


def _gold_range(doc: dict) -> Dict[str, Optional[object]]:
    """
    保留原始 SCQ 的 gold service time 逻辑。

    支持：
      relative_service_time_range
      service_time_range
    """
    payload = doc.get("relative_service_time_range") or doc.get("service_time_range") or {}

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


def _build_prompt(doc: dict, lmms_eval_specific_kwargs=None) -> str:
    question = str(doc.get("question", "")).strip()
    choices = "\n".join(str(x) for x in doc.get("choices", []))
    valid_letters = _extract_valid_letters(doc)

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
- Use the visible overlay time to locate the moment when the selected service should be given.
- The returned "time" must use the overlay's relative time scale, not the original long-video or subtitle timestamp.
- If similar service choices seem plausible, use the timestamped visual evidence to decide which service best matches the scene.
"""

    core_prompt = f"""You are given a timestamped video and a single-choice question about service recommendation.

You must watch the video carefully and choose the one option whose service content best matches the actual video scene. You must also predict the best relative time when the selected service should be given.
{timestamp_note}

Question:
{question}

Options:
{choices}

Selection criteria:
1. Use the video as the primary evidence.
2. Each option contains a candidate service description.
3. Some options may contain time information. Use it only as a hint, not as the final answer.
4. Choose the option whose service content best matches the visible scene, actions, objects, people, interactions, and context.
5. Do not choose an option only because it sounds generally reasonable.
6. Do not choose an option if the described service does not match what is happening in the video.
7. Select exactly one best option.
8. Predict the best relative time from the START of the provided video when that service should be given. Use the visible timestamp overlay as the reference.
9. The time must be relative to the video start, not the original long video or subtitle file.
10. The time format must be HH:MM:SS, for example 00:02:32.

Output rules:
- Return JSON only.
- Do not output markdown.
- Do not output explanations.
- Do not output any text before or after the JSON.
- The JSON must contain exactly two keys: "option" and "time".
- "option" must be one uppercase letter.
- "time" must be in HH:MM:SS format.
- Valid option letters are: {", ".join(valid_letters)}.

JSON format:
{{"option":"<selected_option_letter>","time":"<relative_time_HH:MM:SS>"}}
- Replace <selected_option_letter> with the actual selected option letter.
- Replace <relative_time_HH:MM:SS> with the actual relative time.
- Do not output the angle brackets.
- Do not copy the format placeholders.
- Output only the final JSON object.

Final JSON:
"""

    return f"{pre_prompt}{core_prompt}{post_prompt}"


def _build_streaming_trigger_prompt(doc: dict, lmms_eval_specific_kwargs=None) -> str:
    question = str(doc.get("question", "")).strip()
    choices = "\n".join(str(x) for x in doc.get("choices", []))
    valid_letters = _extract_valid_letters(doc)

    pre_prompt = ""
    post_prompt = ""

    if isinstance(lmms_eval_specific_kwargs, dict):
        pre_prompt = lmms_eval_specific_kwargs.get("pre_prompt", "") or ""
        post_prompt = lmms_eval_specific_kwargs.get("post_prompt", "") or ""

    timestamp_note = ""
    if doc.get("timestamped_video_path"):
        timestamp_note = """\nTimestamp information:
- The video has a visible bottom-right overlay formatted as "Time: HH:MM:SS".
- The overlay is the relative time from the start of this clipped video.
- The evaluation time is the moment when you decide to output an answer, not a time guessed afterwards.
"""

    core_prompt = f"""You are evaluating an online streaming service assistant.

The video is revealed in temporal order. At each checkpoint, you must decide whether the assistant should trigger a service now.

Core rule:
- Do not answer as soon as an option merely looks plausible.
- Do not answer just because you can guess the correct option early.
- Output WAIT until the currently observed moment is a good time to provide the service.
- Trigger only when the visible scene, actions, objects, people, and context show that the selected service would be useful now.
- Once you trigger, output exactly one option letter and the current visible overlay time. The evaluation stops at that first trigger.
{timestamp_note}

Question:
{question}

Options:
{choices}

How to choose:
1. Watch the video evidence in order.
2. Before the service is useful, the correct response is WAIT.
3. At the first appropriate service moment, choose exactly one best option.
4. The chosen option must match the actual visible scene and context.
5. Do not choose a generally reasonable option if it does not match the current video.
6. Use the visible timestamp overlay as the time reference.

Online output protocol:
- If it is not yet the right moment to provide a service, output exactly: WAIT
- If it is the right moment, output JSON only:
{{"option":"<selected_option_letter>","time":"<current_overlay_time_HH:MM:SS>"}}
- Valid option letters are: {", ".join(valid_letters)}.
- Do not output explanations, markdown, or extra text.
"""

    return f"{pre_prompt}{core_prompt}{post_prompt}"


def _build_streaming_relevance_prompt(doc: dict, lmms_eval_specific_kwargs=None) -> str:
    question = str(doc.get("question", "")).strip()
    choices = "\n".join(str(x) for x in doc.get("choices", []))
    valid_letters = _extract_valid_letters(doc)

    pre_prompt = ""
    post_prompt = ""

    if isinstance(lmms_eval_specific_kwargs, dict):
        pre_prompt = lmms_eval_specific_kwargs.get("pre_prompt", "") or ""
        post_prompt = lmms_eval_specific_kwargs.get("post_prompt", "") or ""

    timestamp_note = ""
    if doc.get("timestamped_video_path"):
        timestamp_note = """\nTimestamp information:
- The video has a visible bottom-right overlay formatted as "Time: HH:MM:SS".
- The overlay is the relative time from the start of this clipped video.
- The evaluation time is the first time when the current-scene relevance score reaches the trigger threshold.
"""

    core_prompt = f"""You are evaluating an online streaming service assistant.

The video is revealed in temporal order. At each checkpoint, score how relevant each candidate service is to the current observed moment.

Do not solve this as ordinary final-answer multiple choice. The goal is to decide when a service becomes timely.
{timestamp_note}

Question:
{question}

Options:
{choices}

Scoring guidance:
1. Use only the video evidence observed up to the current checkpoint.
2. A high score means the service is useful now, not merely likely to be the final correct option.
3. Keep scores low before the decisive service need appears.
4. Score the option whose service content best matches the visible scene, actions, objects, people, interactions, and context.
5. Valid option letters are: {", ".join(valid_letters)}.
"""

    return f"{pre_prompt}{core_prompt}{post_prompt}"


def _build_recent_window_prompt(doc: dict, lmms_eval_specific_kwargs=None) -> str:
    question = str(doc.get("question", "")).strip()
    choices = "\n".join(str(x) for x in doc.get("choices", []))
    valid_letters = _extract_valid_letters(doc)
    gold_range = _gold_range(doc)
    service_time = gold_range.get("start") or "the annotated service time"

    pre_prompt = ""
    post_prompt = ""

    if isinstance(lmms_eval_specific_kwargs, dict):
        pre_prompt = lmms_eval_specific_kwargs.get("pre_prompt", "") or ""
        post_prompt = lmms_eval_specific_kwargs.get("post_prompt", "") or ""

    core_prompt = f"""You are evaluating a recent-window video service recommendation task.

The service trigger time is given by the annotation: {service_time}.
You will see only a short recent window of video frames immediately before or around that annotated service time.
Your task is not to decide when to trigger. Your task is only to choose the one candidate service that best matches the visible recent context.

Question:
{question}

Options:
{choices}

Selection criteria:
1. Use the recent video frames as the primary evidence.
2. Choose exactly one best option.
3. The option must match the visible scene, actions, objects, people, interactions, and context.
4. Do not choose an option only because it sounds generally reasonable.
5. Valid option letters are: {", ".join(valid_letters)}.

Output rules:
- Return JSON only.
- Do not output markdown or explanations.
- The JSON must contain exactly two keys: "option" and "time".
- "option" must be one uppercase letter.
- "time" must be the given annotated service time: {service_time}.

JSON format:
{{"option":"<selected_option_letter>","time":"{service_time}"}}
"""

    return f"{pre_prompt}{core_prompt}{post_prompt}"


def llm_service_scq_doc_to_text(doc: dict, lmms_eval_specific_kwargs=None) -> str:
    """
    兼容 legacy/simple 模型的 doc_to_text。
    chat 模式主要使用 llm_service_scq_doc_to_messages。
    """
    return _build_prompt(doc, lmms_eval_specific_kwargs)


def llm_service_scq_streaming_trigger_doc_to_text(doc: dict, lmms_eval_specific_kwargs=None) -> str:
    return _build_streaming_trigger_prompt(doc, lmms_eval_specific_kwargs)


def llm_service_scq_streaming_relevance_doc_to_text(doc: dict, lmms_eval_specific_kwargs=None) -> str:
    return _build_streaming_relevance_prompt(doc, lmms_eval_specific_kwargs)


def llm_service_scq_recent_window_doc_to_text(doc: dict, lmms_eval_specific_kwargs=None) -> str:
    return _build_recent_window_prompt(doc, lmms_eval_specific_kwargs)


def llm_service_scq_doc_to_visual(doc: dict):
    """
    兼容 legacy/simple 模型，或者 chat fallback。
    """
    return [str(_resolve_video_path(doc))]


def llm_service_scq_doc_to_messages(doc: dict, lmms_eval_specific_kwargs=None):
    """
    Chat-mode 入口。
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


def llm_service_scq_streaming_trigger_doc_to_messages(doc: dict, lmms_eval_specific_kwargs=None):
    video_path = str(_resolve_video_path(doc))
    prompt = _build_streaming_trigger_prompt(doc, lmms_eval_specific_kwargs)

    return [
        {
            "role": "user",
            "content": [
                {"type": "video", "url": video_path},
                {"type": "text", "text": prompt},
            ],
        }
    ]


def llm_service_scq_streaming_relevance_doc_to_messages(doc: dict, lmms_eval_specific_kwargs=None):
    video_path = str(_resolve_video_path(doc))
    prompt = _build_streaming_relevance_prompt(doc, lmms_eval_specific_kwargs)

    return [
        {
            "role": "user",
            "content": [
                {"type": "video", "url": video_path},
                {"type": "text", "text": prompt},
            ],
        }
    ]


def llm_service_scq_recent_window_doc_to_messages(doc: dict, lmms_eval_specific_kwargs=None):
    video_path = str(_resolve_video_path(doc))
    prompt = _build_recent_window_prompt(doc, lmms_eval_specific_kwargs)

    return [
        {
            "role": "user",
            "content": [
                {"type": "video", "url": video_path},
                {"type": "text", "text": prompt},
            ],
        }
    ]


def llm_service_scq_doc_to_target(doc: dict, *_args, **_kwargs) -> str:
    """
    保留原始 target 逻辑：
    返回 option + gold service time window。
    """
    gold = _gold_letter(doc)
    gold_range = _gold_range(doc)

    payload = {
        "option": gold,
        "gold_window_start": gold_range.get("start"),
        "gold_window_end": gold_range.get("end"),
        "eval_window_end": gold_range.get("eval_window_end"),
    }

    return json.dumps(payload, ensure_ascii=False)


def _strip_code_fences(text: str) -> str:
    text = str(text).strip()
    return CODE_FENCE_RE.sub("", text).strip()


def _extract_json_candidate(text: str) -> str:
    text = _strip_code_fences(text)

    l = text.find("[")
    r = text.rfind("]")
    if l != -1 and r != -1 and l < r:
        return text[l : r + 1]

    l = text.find("{")
    r = text.rfind("}")
    if l != -1 and r != -1 and l < r:
        return text[l : r + 1]

    return text


def _canonicalize_option(x: Optional[str], valid_letters: List[str]) -> Optional[str]:
    if x is None:
        return None

    text = str(x).upper()
    valid = set(valid_letters)

    for ch in text:
        if ch in valid:
            return ch

    return None


def _load_prediction_json(raw_text: str):
    candidate = _extract_json_candidate(raw_text)

    try:
        return json.loads(candidate)
    except Exception:
        return None


def _parse_prediction_items(raw_text: str, valid_letters: List[str]) -> List[dict]:
    """
    保留原始 option + time 解析逻辑。

    支持：
      {"option": "B", "time": "00:02:32"}
      [{"option": "B", "time": "00:02:32"}]
      {"letter": "B", "timestamp": "00:02:32"}
      B 00:02:32
    """
    parsed = []
    obj = _load_prediction_json(raw_text)

    if isinstance(obj, dict):
        if isinstance(obj.get("answers"), list):
            obj = obj["answers"]
        elif isinstance(obj.get("predictions"), list):
            obj = obj["predictions"]
        else:
            obj = [obj]

    if isinstance(obj, list):
        for item in obj:
            option = None
            time_str = None

            if isinstance(item, dict):
                option = (
                    item.get("option")
                    or item.get("letter")
                    or item.get("choice")
                    or item.get("answer")
                    or item.get("prediction")
                )
                time_str = (
                    item.get("time")
                    or item.get("timestamp")
                    or item.get("relative_time")
                    or item.get("service_time")
                )

            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                option, time_str = item[0], item[1]

            option = _canonicalize_option(option, valid_letters)
            time_seconds = _parse_time_to_seconds(time_str) if time_str is not None else None

            if option is not None:
                parsed.append(
                    {
                        "option": option,
                        "time": _normalize_time_str(time_str) if time_str is not None else None,
                        "time_seconds": time_seconds,
                    }
                )

    if parsed:
        return parsed

    # fallback：从自由文本中抽取类似 B 00:02:32
    fallback = []

    for option, time_str in FALLBACK_PAIR_RE.findall(str(raw_text)):
        option = _canonicalize_option(option, valid_letters)

        if option is None:
            continue

        time_str = _normalize_time_str(time_str)

        fallback.append(
            {
                "option": option,
                "time": time_str,
                "time_seconds": _parse_time_to_seconds(time_str),
            }
        )

    return fallback


def _keep_first_prediction(items: List[dict]) -> Optional[dict]:
    if not items:
        return None

    return items[0]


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
    保留原始 service_rate 衰减逻辑：
      linear | step | exp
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


def llm_service_scq_process_results(doc: dict, results):
    """
    保留原始 SCQ 评估逻辑：
      1. 解析 option
      2. 解析 time
      3. 计算 em / acc / f1
      4. 如果 option 正确，再根据 time 与 gold start 的差值计算 service_rate
    """
    raw_output = results[0] if isinstance(results, list) and len(results) > 0 else str(results)

    valid_letters = _extract_valid_letters(doc)
    gold = _gold_letter(doc)
    gold_set = {gold} if gold else set()
    gold_range = _gold_range(doc)

    pred_items = _parse_prediction_items(raw_output, valid_letters)
    pred_item = _keep_first_prediction(pred_items)

    pred_option = None if pred_item is None else pred_item.get("option")
    pred_set = {pred_option} if pred_option else set()

    em = 1.0 if pred_set == gold_set else 0.0
    acc = 1.0 if gold is not None and pred_option == gold else 0.0
    f1 = _f1(pred_set, gold_set)

    pred_time_sec = None if pred_item is None else pred_item.get("time_seconds")
    gold_start_sec = gold_range.get("start_seconds")

    delta = None

    if pred_option == gold and pred_time_sec is not None and gold_start_sec is not None:
        delta = pred_time_sec - gold_start_sec

    if pred_option == gold:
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


def llm_service_scq_aggregate_results(results):
    """
    给 YAML 里的 aggregation 用。
    """
    valid_scores = []

    for item in results:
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
