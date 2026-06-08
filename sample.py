import json
import argparse
import math
import re
from pathlib import Path


def safe_json_loads(x):
    """
    解析 target / filtered_resps。
    它们通常是 JSON 字符串，例如:
    "{\"answer\": false}"
    """
    if x is None:
        return {}

    if isinstance(x, dict):
        return x

    x = str(x).strip()

    try:
        return json.loads(x)
    except Exception:
        pass

    # 兜底：从非标准输出中提取 JSON 对象
    match = re.search(r"\{.*\}", x, flags=re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except Exception:
            return {}

    return {}


def time_to_seconds(t):
    """
    HH:MM:SS -> seconds
    """
    if not t:
        return None

    t = str(t).strip()
    parts = t.split(":")

    if len(parts) != 3:
        return None

    try:
        h, m, s = map(int, parts)
        return h * 3600 + m * 60 + s
    except Exception:
        return None


def compute_em(gold_obj, pred_obj):
    """
    TF 的 EM：只判断 answer 是否一致。
    """
    gold_ans = gold_obj.get("answer", None)
    pred_ans = pred_obj.get("answer", None)

    if isinstance(gold_ans, str):
        gold_ans = gold_ans.lower() == "true"
    if isinstance(pred_ans, str):
        pred_ans = pred_ans.lower() == "true"

    return 1.0 if gold_ans == pred_ans else 0.0


def compute_service_score(gold_obj, pred_obj, window=15):
    """
    只在 gold answer 为 true 时计算 Service Score。
    false 样本没有 gold time，因此返回 NaN。
    """
    gold_ans = gold_obj.get("answer", None)
    pred_ans = pred_obj.get("answer", None)

    if isinstance(gold_ans, str):
        gold_ans = gold_ans.lower() == "true"
    if isinstance(pred_ans, str):
        pred_ans = pred_ans.lower() == "true"

    # gold 为 false：没有服务时间，不计算 service score
    if gold_ans is False:
        return math.nan

    # gold 为 true 但模型预测 false：服务没有触发，得 0
    if gold_ans is True and pred_ans is not True:
        return 0.0

    gold_time = time_to_seconds(gold_obj.get("time"))
    pred_time = time_to_seconds(pred_obj.get("time"))

    if gold_time is None or pred_time is None:
        return 0.0

    error = abs(pred_time - gold_time)

    # linear decay
    score = max(0.0, 1.0 - error / window)

    return score


def nanmean(values):
    valid = [v for v in values if not math.isnan(v)]
    if len(valid) == 0:
        return math.nan
    return sum(valid) / len(valid)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--window", type=float, default=15.0)
    args = parser.parse_args()

    input_path = Path(args.input)

    total = 0
    em_list = []
    service_scores = []

    output_records = []

    with open(input_path, "r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                item = json.loads(line)
            except Exception as e:
                print(f"[Warning] line {line_idx} json load failed: {e}")
                continue

            gold_obj = safe_json_loads(item.get("target"))
            pred_obj = safe_json_loads(item.get("filtered_resps"))

            em = compute_em(gold_obj, pred_obj)
            service_score = compute_service_score(
                gold_obj,
                pred_obj,
                window=args.window,
            )

            item["calc_em"] = em
            item["calc_service_score"] = service_score

            em_list.append(em)
            service_scores.append(service_score)
            output_records.append(item)
            total += 1

    avg_em = sum(em_list) / len(em_list) if em_list else math.nan
    avg_service_score = nanmean(service_scores)

    valid_service_count = len([x for x in service_scores if not math.isnan(x)])

    print("========== TF Evaluation ==========")
    print(f"Input file          : {input_path}")
    print(f"Total samples       : {total}")
    print(f"EM                  : {avg_em:.6f}")
    print(f"Service Score       : {avg_service_score:.6f}")
    print(f"Valid service count : {valid_service_count}")
    print(f"Window              : {args.window}s")
    print(f"Decay               : linear")

    if args.output:
        output_path = Path(args.output)
        with open(output_path, "w", encoding="utf-8") as f:
            for item in output_records:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"Saved to            : {output_path}")


if __name__ == "__main__":
    main()