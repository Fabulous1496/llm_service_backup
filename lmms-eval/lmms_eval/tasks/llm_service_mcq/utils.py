import os
import re
import json
from pathlib import Path
from typing import List, Optional, Set


# =========================
# User-configurable knobs
# =========================
# 默认视频目录根目录：
# 下面应包含：
#   egolife_service_mcq/egolife_service_mcq_q1.mp4
#   teleego_service_mcq/teleego_service_mcq_q1.mp4
#
# 如果你的目录是：
# /mnt/users/fengbailong-20250924/Service5K/llm-service/egolife_service_mcq/egolife_service_mcq_q1.mp4
# 那么默认值就是对的。
DEFAULT_VIDEO_ROOT = "/mnt/users/fengbailong-20250924/llm-service/videos"

VIDEO_ROOT = Path(os.getenv("SERVICE_MCQ_VIDEO_ROOT", DEFAULT_VIDEO_ROOT))
TIMESTAMP_ROOT = Path(os.getenv("SERVICE_MCQ_TIMESTAMP_ROOT", "/mnt/users/fengbailong-20250924/Video_timestamp"))

# 如果只跑单个任务，也可以直接指定完整视频目录，例如：
# export SERVICE_MCQ_VIDEO_DIR=/mnt/users/fengbailong-20250924/Service5K/llm-service/egolife_service_mcq
VIDEO_DIR_OVERRIDE = os.getenv("SERVICE_MCQ_VIDEO_DIR", "").strip()

VIDEO_EXTS = [".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"]

CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.I)


def _video_dir_for_doc(doc: dict) -> Path:
    """
    根据 doc 的 dataset_mode 自动定位视频目录。

    例如：
      dataset_mode = egolife
      -> /mnt/.../llm-service/egolife_service_mcq

      dataset_mode = teleego
      -> /mnt/.../llm-service/teleego_service_mcq

    如果设置了 SERVICE_MCQ_VIDEO_DIR，则优先使用该目录。
    """
    if VIDEO_DIR_OVERRIDE:
        return Path(VIDEO_DIR_OVERRIDE)

    dataset_mode = str(doc.get("dataset_mode", "")).strip().lower()

    if dataset_mode in {"egolife", "teleego"}:
        return VIDEO_ROOT / f"{dataset_mode}_service_mcq"

    # fallback：如果 dataset_mode 缺失，默认走 egolife_service_mcq
    return VIDEO_ROOT / "egolife_service_mcq"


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
    当前 QA JSON 已经删除 video_paths 和 merged_video，
    所以主要根据 id 和 dataset_mode 到视频目录里找：

      egolife_service_mcq_q{id}.mp4
      teleego_service_mcq_q{id}.mp4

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
            f"Please set SERVICE_MCQ_VIDEO_ROOT or SERVICE_MCQ_VIDEO_DIR correctly."
        )

    qid = doc.get("id")
    source_stem = Path(str(doc.get("source", ""))).stem
    category = video_dir.name

    # 1. 精确匹配：egolife_service_mcq_q1.mp4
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
    """
    从 choices 中提取有效选项字母。
    例如：
      A. xxx
      B. xxx
    -> ["A", "B", ...]
    """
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


def _gold_letters(doc: dict) -> List[str]:
    """
    支持两种 gold 格式：

    1. gold_letters:
       ["A", "C", "D"]

    2. gold_canonical:
       "ACD"
    """
    valid_letters = _extract_valid_letters(doc)
    valid_set = set(valid_letters)

    gold_set: Set[str] = set()

    if doc.get("gold_letters"):
        for x in doc["gold_letters"]:
            ch = str(x).strip().upper()
            if ch in valid_set:
                gold_set.add(ch)

    elif doc.get("gold_canonical"):
        for ch in str(doc["gold_canonical"]).upper():
            if ch in valid_set:
                gold_set.add(ch)

    # 按 choices 中的顺序返回，而不是简单字母排序
    return [ch for ch in valid_letters if ch in gold_set]


def _canonical_answer(letters: List[str], valid_letters: Optional[List[str]] = None) -> str:
    """
    将 ["D", "A", "C"] 规范化为 "ACD"。
    """
    if valid_letters is None:
        valid_letters = [chr(ord("A") + i) for i in range(26)]

    letter_set = set(str(x).strip().upper() for x in letters)
    return "".join([ch for ch in valid_letters if ch in letter_set])


def _strip_code_fences(text: str) -> str:
    text = str(text).strip()
    return CODE_FENCE_RE.sub("", text).strip()


def _try_parse_json_answer(raw_text: str, valid_letters: List[str]) -> List[str]:
    """
    尽量兼容模型输出 JSON 的情况，例如：

    {"answer": "ACD"}
    {"answers": ["A", "C", "D"]}
    ["A", "C", "D"]
    [{"option": "A"}, {"option": "C"}, {"option": "D"}]
    """
    text = _strip_code_fences(raw_text)

    candidates = []

    # 提取 JSON 对象或数组片段
    l_obj, r_obj = text.find("{"), text.rfind("}")
    l_arr, r_arr = text.find("["), text.rfind("]")

    if l_arr != -1 and r_arr != -1 and l_arr < r_arr:
        candidates.append(text[l_arr : r_arr + 1])

    if l_obj != -1 and r_obj != -1 and l_obj < r_obj:
        candidates.append(text[l_obj : r_obj + 1])

    candidates.append(text)

    valid_set = set(valid_letters)

    for cand in candidates:
        try:
            obj = json.loads(cand)
        except Exception:
            continue

        letters = []

        if isinstance(obj, str):
            letters.extend([ch for ch in obj.upper() if ch in valid_set])

        elif isinstance(obj, list):
            for item in obj:
                if isinstance(item, str):
                    letters.extend([ch for ch in item.upper() if ch in valid_set])
                elif isinstance(item, dict):
                    value = (
                        item.get("answer")
                        or item.get("answers")
                        or item.get("option")
                        or item.get("letter")
                        or item.get("choice")
                        or item.get("prediction")
                    )
                    if isinstance(value, list):
                        for v in value:
                            letters.extend([ch for ch in str(v).upper() if ch in valid_set])
                    elif value is not None:
                        letters.extend([ch for ch in str(value).upper() if ch in valid_set])

        elif isinstance(obj, dict):
            value = (
                obj.get("answer")
                or obj.get("answers")
                or obj.get("option")
                or obj.get("options")
                or obj.get("letter")
                or obj.get("choice")
                or obj.get("choices")
                or obj.get("prediction")
                or obj.get("predictions")
            )

            if isinstance(value, list):
                for v in value:
                    if isinstance(v, dict):
                        vv = (
                            v.get("answer")
                            or v.get("option")
                            or v.get("letter")
                            or v.get("choice")
                            or v.get("prediction")
                        )
                        if vv is not None:
                            letters.extend([ch for ch in str(vv).upper() if ch in valid_set])
                    else:
                        letters.extend([ch for ch in str(v).upper() if ch in valid_set])

            elif value is not None:
                letters.extend([ch for ch in str(value).upper() if ch in valid_set])

        if letters:
            return _dedup_by_valid_order(letters, valid_letters)

    return []


def _dedup_by_valid_order(letters: List[str], valid_letters: List[str]) -> List[str]:
    letter_set = set(str(x).strip().upper() for x in letters)
    return [ch for ch in valid_letters if ch in letter_set]


def _parse_pred_letters(raw_text: str, valid_letters: List[str]) -> List[str]:
    """
    解析模型输出，兼容以下情况：

    ACD
    A, C, D
    Answer: ACD
    The answer is A, C and D.
    {"answer": "ACD"}
    ["A", "C", "D"]
    """
    if raw_text is None:
        return []

    text = _strip_code_fences(str(raw_text))
    if "</think>" in text:
        text = text.split("</think>")[-1].strip()
    answer_tag = re.search(r"<answer>(.*?)</answer>", text, flags=re.I | re.S)
    if answer_tag:
        text = answer_tag.group(1).strip()
    valid_set = set(valid_letters)

    # 1. 优先解析 JSON
    json_letters = _try_parse_json_answer(text, valid_letters)
    if json_letters:
        return json_letters

    # 2. 如果整行就是 ACD / A,C,D / A C D
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    for line in reversed(lines):
        compact = re.sub(r"[^A-Za-z]", "", line).upper()
        if compact and all(ch in valid_set for ch in compact):
            return _dedup_by_valid_order(list(compact), valid_letters)

    # 3. 解析 Answer: ACD / The answer is ACD
    answer_pattern = re.compile(
        r"(?:answer|answers|option|options|choice|choices|selected)\s*(?:is|are|:|：|-)?\s*([A-Za-z,\s;/+&]+)",
        flags=re.I,
    )
    matches = answer_pattern.findall(text)

    for m in reversed(matches):
        letters = [ch for ch in m.upper() if ch in valid_set]
        if letters:
            return _dedup_by_valid_order(letters, valid_letters)

    # 4. 兜底：提取独立字母 token，避免从单词 answer 里误抽 A/E
    token_letters = []
    for m in re.finditer(r"(?<![A-Za-z])([A-Za-z])(?![A-Za-z])", text):
        ch = m.group(1).upper()
        if ch in valid_set:
            token_letters.append(ch)

    return _dedup_by_valid_order(token_letters, valid_letters)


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


def _build_prompt(doc: dict, lmms_eval_specific_kwargs=None) -> str:
    question = str(doc.get("question", "")).strip()
    choices = "\n".join(str(x) for x in doc.get("choices", []))
    valid_letters = _extract_valid_letters(doc)
    num_options = len(valid_letters)
    num_correct = len(doc.get("gold_letters", [])) or 3
    num_distractors = max(num_options - num_correct, 0)

    pre_prompt = ""
    post_prompt = ""

    if isinstance(lmms_eval_specific_kwargs, dict):
        pre_prompt = lmms_eval_specific_kwargs.get("pre_prompt", "") or ""
        post_prompt = lmms_eval_specific_kwargs.get("post_prompt", "") or ""

    has_timestamped_video = bool(doc.get("timestamped_video_path"))
    timestamp_note = ""
    if has_timestamped_video:
        timestamp_note = """\nImportant timestamp information:
- This video has a visible overlay in the bottom-right corner, formatted like "Time: HH:MM:SS".
- The overlay time is the relative time from the start of this clipped video.
- Each option begins with a candidate time interval. Use the visible overlay time to locate that interval in the video.
- First inspect what actually happens around each candidate interval, then decide whether that option's service content matches the scene.
- If an option's service content is plausible in general but does not match the visual evidence near its candidate time, do not select it.
"""

    dataset_structure_note = f"""\nImportant option structure:
- Among the {num_options} options, exactly {num_correct} options are correct and exactly {num_distractors} options are distractors.
- The distractors are constructed by confusing the correct options in two ways: time confusion and event confusion.
- A time-confusion distractor may describe a service that belongs to another timestamp, not the timestamp shown in that option.
- An event-confusion distractor may use a plausible timestamp but describe the wrong event, object, action, person, or service content.
- For similar-looking options, compare both the candidate time and the described event carefully before selecting.
"""

    core_prompt = f"""You are given a timestamped video and a multi-select question about service recommendation.

You must watch the video carefully and choose the options whose service content is appropriate for the actual video scene.
{timestamp_note}
{dataset_structure_note}

Question:
{question}

Options:
{choices}

Selection criteria:
1. Use the video as the primary evidence; do not answer from the option text alone.
2. Each option contains a candidate time interval, service type, and service content.
3. For each option, locate its candidate time interval using the visible timestamp overlay, then verify the action, objects, people, interaction, place, and scene context.
4. Select an option only when both the time-local visual evidence and the service content match.
5. Reject options whose timestamp points to a different event, whose service content is unsupported, or whose wording is only generally reasonable.
6. Some options share similar times or similar service descriptions. Treat these as likely time-confusion or event-confusion distractors; compare them pair by pair and keep only the ones grounded in the video.
7. There are exactly {num_correct} correct answers. Select exactly {num_correct} correct options; if more than {num_correct} look possible, choose the {num_correct} best-supported by visual evidence.

Output rules:
- Think step by step internally if needed, but do not include reasoning in the final response.
- Return only the selected option letters.
- Put the letters in alphabetical order.
- Do not output explanations.
- Do not output timestamps.
- Do not output JSON.
- Do not output words such as "Answer:".
- Do not use spaces, commas, periods, brackets, or line breaks.
- Valid option letters are: {", ".join(valid_letters)}.

Final answer:
"""

    return f"{pre_prompt}{core_prompt}{post_prompt}"


def llm_service_mcq_doc_to_text(doc: dict, lmms_eval_specific_kwargs=None) -> str:
    """
    兼容 legacy/simple 模型的 doc_to_text。
    chat 模式主要使用 llm_service_mcq_doc_to_messages。
    """
    return _build_prompt(doc, lmms_eval_specific_kwargs)


def llm_service_mcq_doc_to_visual(doc: dict):
    """
    兼容 legacy/simple 模型，或者 chat fallback。
    """
    return [str(_resolve_video_path(doc))]


def llm_service_mcq_doc_to_messages(doc: dict, lmms_eval_specific_kwargs=None):
    """
    Chat-mode 入口。

    返回格式：
    [
      {
        "role": "user",
        "content": [
          {"type": "video", "url": "...mp4"},
          {"type": "text", "text": "...prompt..."}
        ]
      }
    ]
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


def llm_service_mcq_doc_to_target(doc: dict, *_args, **_kwargs) -> str:
    """
    返回标准答案，例如 ACD。
    """
    valid_letters = _extract_valid_letters(doc)
    gold = _gold_letters(doc)
    return _canonical_answer(gold, valid_letters)


def llm_service_mcq_process_results(doc: dict, results):
    """
    results 通常是 [model_output]。
    只评估选项字母，不再评估时间。
    """
    raw_output = results[0] if isinstance(results, list) and len(results) > 0 else str(results)

    # DEBUG #################################
    print("RAW RESPONSE:", repr(results[0]))
    #########################################

    valid_letters = _extract_valid_letters(doc)
    gold_letters = _gold_letters(doc)
    pred_letters = _parse_pred_letters(raw_output, valid_letters)

    gold_set = set(gold_letters)
    pred_set = set(pred_letters)

    tp = len(pred_set & gold_set)

    em = 1.0 if pred_set == gold_set else 0.0
    acc = tp / len(gold_set) if gold_set else 0.0
    f1 = _f1(pred_set, gold_set)

    return {
        "em": em,
        "acc": acc,
        "f1": f1,
    }


def llm_service_mcq_aggregate_results(results):
    """
    给 YAML 里的 aggregation 用。
    """
    if not results:
        return 0.0
    return sum(float(x) for x in results) / len(results)
