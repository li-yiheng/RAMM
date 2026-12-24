#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import csv
import html
import io
import json
import math
import re
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from urllib.parse import unquote


def string(x):
    return "" if x is None else str(x).strip()


def basename(x):
    path = string(x).split("?", 1)[0].split("#", 1)[0].replace("\\", "/")
    name = unquote(path.rsplit("/", 1)[-1]).strip()
    return "" if name.casefold() in ("", "null", "none", "nan", "n/a", "-1") else name


def image_list(x):
    parts = x if isinstance(x, list) else [x]
    return {n for p in parts for n in map(basename, string(p).split("|")) if n}


def text_key(x):
    
    return re.sub(r"[^0-9\u4e00-\u9fff]", "", html.unescape(string(x)))


def label(x):
    v = string(x).lower()
    return {"0.0": "0", "1.0": "1", "real": "0", "fake": "1"}.get(v, v)


def id_precision(raw):
    
    try:
        n = Decimal(raw)
        if not n.is_finite() or n <= 0 or n != n.to_integral_value() or n.adjusted() > 32:
            return "缺失或异常", None
        if n.as_tuple().exponent > 0:
            return "未精确到个位", None
        return "表示到个位", str(int(n))
    except (InvalidOperation, ValueError):
        return "缺失或异常", None


def load_sources(json_path, csv_path):
    with json_path.open(encoding="utf-8-sig") as f:
        data = json.load(f, parse_int=str, parse_float=str)
    if not isinstance(data, list) or not data or any(not isinstance(r, dict) for r in data):
        raise ValueError(f"{json_path} 应为非空 JSON 对象数组")
    raw = csv_path.read_bytes()
    try:
        content = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        content = raw.decode("gb18030")
    reader = csv.DictReader(io.StringIO(content, newline=""), strict=True)
    reader.fieldnames = [h.strip() for h in (reader.fieldnames or [])]
    for key in ["post_id", "image_id", "content", "label", "category"]:
        if reader.fieldnames.count(key) != 1:
            raise ValueError(f"原始 CSV 缺少列或存在重复列 {key}")
    origin = list(reader)
    if not origin or any(None in r or None in r.values() for r in origin):
        raise ValueError("原始 CSV 为空或存在列数不正确的记录")
    return data, origin


def match(data, origin):
    index = defaultdict(set)
    raw_images = []
    for j, row in enumerate(origin):
        names = image_list(row["image_id"])
        raw_images.append(names)
        for name in names:
            index[name.casefold()].add(j)
    
    names = [image_list(row.get("image")) for row in data]
    candidates = [set().union(*(index.get(n.casefold(), set()) for n in ns)) for ns in names]
    reverse = Counter(j for cand in candidates for j in cand)
    ids = Counter(string(r.get("id")) for r in data)
    summary = {
        "JSON条数": len(data), "CSV条数": len(origin),
        "CSV不同post_id数": len({string(r["post_id"]) for r in origin}),
        "CSV的ID精度": dict(Counter(id_precision(string(r["post_id"]))[0] for r in origin)),
        "图名双向唯一": 0, "其中需忽略大小写": 0, "汉字和数字序列一致": 0,
        "真假标签一致": 0, "Qwen与原始类别不同": 0,
    }
    maps, issues = [], []
    for i, (a, cand) in enumerate(zip(data, candidates)):
        pid = string(a.get("id"))
        errors = []
        if not re.fullmatch(r"[0-9]+", pid) or ids[pid] != 1:
            errors.append("JSON id 缺失、非数字或重复")
        if len(cand) != 1:
            errors.append(f"图片命中 {len(cand)} 条 CSV 记录")
        elif reverse[next(iter(cand))] != 1:
            errors.append("同一条 CSV 记录命中了多个 JSON 样本")
        else:
            j = next(iter(cand))
            b = origin[j]
            summary["图名双向唯一"] += 1
            summary["其中需忽略大小写"] += not (names[i] & raw_images[j])
            key = text_key(a.get("text"))
            if not key or key != text_key(b["content"]):
                errors.append("正文的汉字和数字序列为空或不一致")
            else:
                summary["汉字和数字序列一致"] += 1
            gold = label(a.get("label"))
            if gold not in ("0", "1") or gold != label(b["label"]):
                errors.append("真假标签不一致或无效")
            else:
                summary["真假标签一致"] += 1
            cat = string(b["category"])
            if cat.casefold() in ("", "null", "none", "nan", "n/a"):
                errors.append("原始类别为空")
            summary["Qwen与原始类别不同"] += string(a.get("category")) != cat
            raw_id = string(b["post_id"])
            _, exact = id_precision(raw_id)
            if exact is not None and exact != pid:
                errors.append("CSV 中可读至个位的 ID 与 JSON 不符")
            if not errors:
                maps.append(dict(post_id=pid, category=cat, label=int(gold), json_index=i,
                                 csv_record=j + 1, image_filename="|".join(sorted(names[i])),
                                 csv_post_id_raw=raw_id))
        if errors:
            issues.append(dict(json_index=i, id=pid, problems=errors,
                               csv_records=[x + 1 for x in sorted(cand)]))
    summary["通过核验"] = len(maps)
    summary["原始类别分布"] = dict(Counter(m["category"] for m in maps).most_common())
    summary["完整映射"] = len(data) == len(origin) == len(maps) == len(reverse) and not issues
    return maps, summary, issues


def verified_mapping(json_path, output_dir, split="test"):
    csv_path = json_path.parent.parent / "original" / f"{split}.csv"
    data, origin = load_sources(json_path, csv_path)
    rows, report, issues = match(data, origin)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / f"{split}_alignment_report.json"
    report_path.write_text(json.dumps(dict(summary=report, issues=issues), ensure_ascii=False, indent=2)
                           + "\n", encoding="utf-8")
    print(f"\n[{split}] CSV 中有 {report['CSV不同post_id数']} 个不同的 post_id，"
          f"图片双向唯一 {report['图名双向唯一']}，文本核验一致 {report['汉字和数字序列一致']}，"
          f"标签一致 {report['真假标签一致']}，通过 {len(rows)}/{len(data)}。")
    if not report["完整映射"]:
        raise ValueError(f"无法全量一一对应，未生成本次映射，未计算分组指标。请检查 {report_path}")
    path = output_dir / f"{split}_origin_verified.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"已保存 {path}")
    return rows


def group_test(json_path, output_dir, epoch, post_ids, labels, probs, metric_fn=None, log=None):
    rows = verified_mapping(json_path, output_dir)
    ids = [string(x) for x in post_ids]
    by_id = {r["post_id"]: r for r in rows}
    if not (len(rows) == len(ids) == len(labels) == len(probs)) or set(ids) != set(by_id):
        raise ValueError("预测和本次测试集的样本 ID 不完全对应")
    groups = defaultdict(list)
    for i, pid in enumerate(ids):
        if labels[i] != by_id[pid]["label"]:
            raise ValueError(f"ID {pid} 的预测记录与数据集的真假标签不符")
        if not math.isfinite(probs[i]) or not 0 <= probs[i] <= 1:
            raise ValueError(f"ID {pid} 的概率无效")
        groups[by_id[pid]["category"]].append(i)

    result = {}
    print(f"\n[Epoch {epoch} Test] 按 CSV 原始类别统计，共 {len(ids)} 条")
    for cat, ix in sorted(groups.items()):
        true = [labels[i] for i in ix]
        prob = [probs[i] for i in ix]
        if metric_fn is not None:
            scores = metric_fn(true, prob)
            acc, f1 = scores["accuracy"], scores["f1"]
        else:
            from sklearn.metrics import accuracy_score, f1_score
            pred = [int(p >= 0.5) for p in prob]
            acc = float(accuracy_score(true, pred))
            f1 = float(f1_score(true, pred, zero_division=0))
        result[cat] = {"n": len(ix), "accuracy": acc, "f1": f1}
        if log is not None:
            log.inference("category", epoch=epoch, split="test", category=cat, **result[cat])
        print(f"{cat}\tn={len(ix)}\tAccuracy={acc:.4f}\tF1={f1:.4f}")
    dest = output_dir / "test_by_original_category.json"
    dest.write_text(json.dumps(dict(epoch=epoch, n_test=len(ids), by_category=result),
                               ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"分类别结果已保存到 {dest}")
    if log is not None:
        log.inference("complete", epoch=epoch, split="test", n=len(ids), categories=len(result))


def main():
    p = argparse.ArgumentParser(description="只核查原始类别，或用已有预测重算。不会训练模型。")
    p.add_argument("--data_dir", type=Path, default=Path("data/weibo"))
    p.add_argument("--output_dir", type=Path, default=Path("outputs/weibo"))
    p.add_argument("--split", choices=["train", "val", "test", "all"], default="test")
    p.add_argument("--retry", action="store_true", help="只使用输出目录里已保存的测试预测")
    args = p.parse_args()
    if args.retry and args.split != "test":
        p.error("--retry 只适用于 test")
    if args.retry:
        from runlog import RunLog
        log = RunLog(args.output_dir)
        log.inference("retry_start", split="test")
    errors = []
    for s in (["test", "val", "train"] if args.split == "all" else [args.split]):
        jp = args.data_dir / "annotated" / f"{s}.json"
        try:
            if args.retry:
                pred = args.output_dir / "test_predictions_for_retry.json"
                final = args.output_dir / "final_metrics.json"
                if not pred.is_file():
                    raise ValueError(f"未找到逐样本预测 {pred}，不能从整体指标推算分组结果")
                if final.is_file() and final.stat().st_mtime_ns > pred.stat().st_mtime_ns:
                    raise ValueError("预测备份早于最近一次训练结果，请核对实验目录")
                saved = json.loads(pred.read_text(encoding="utf-8"))
                group_test(jp, args.output_dir, log=log, **saved)
            else:
                verified_mapping(jp, args.output_dir, s)
        except (OSError, ValueError, csv.Error) as exc:
            if args.retry:
                log.inference("retry_error", error=str(exc))
            errors.append(f"[{s}] {exc}")
    if errors:
        raise SystemExit("\n".join(errors))


if __name__ == "__main__":
    main()
