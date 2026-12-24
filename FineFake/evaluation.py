import argparse
import csv
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

from runlog import sample_key


ROOT = Path(__file__).resolve().parent
SPLITS = ("train", "val", "test")


def read_records(path):
    with path.open(encoding="utf-8-sig") as stream:
        records = json.load(stream)
    if isinstance(records, dict):
        records = next((records[k] for k in ("data", "records", "items", "annotations", "samples")
                        if isinstance(records.get(k), list)), None)
    if not isinstance(records, list) or not records or not all(isinstance(r, dict) for r in records):
        raise ValueError(f"{path} 需要非空 JSON 数组")
    return records


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def label(value, fake_label):
    if isinstance(value, str):
        value = value.strip()
    if value in (0, 1, "0", "1"):
        return int(value)
    if isinstance(value, str):
        word = value.lower()
        if word in ("real", "true", "genuine"):
            return 1 - fake_label
        if word in ("fake", "false"):
            return fake_label
    raise ValueError(f"无法解析二分类标签 {value!r}")


def clean_topic(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("topic 缺失或为空")
    return " ".join(value.split())


def verify_topics(path, output_dir, split="test", raw_path=None, fake_label=0):
    path, output_dir = Path(path), Path(output_dir)
    items = read_records(path)
    if raw_path is None:
        source = path.parent.parent / "raw" / f"{split}.json"
        raw_path = source if source.is_file() else None
    raw = read_records(Path(raw_path)) if raw_path is not None else None
    missing, issues, verified = [], [], []
    counts = defaultdict(Counter)
    exact = 0
    matched = 0
    if raw is not None and len(raw) != len(items):
        issues.append(dict(error="原始数据与叙事版条数不同", original=len(raw), annotated=len(items)))
    for index, item in enumerate(items):
        narrative = item.get("core_narrative")
        absent = not isinstance(narrative, str) or not narrative.strip()
        if absent:
            missing.append(index)
        try:
            topic = clean_topic(item.get("topic"))
            truth = label(item.get("label"), fake_label)
            if "text" not in item or "image_path" not in item:
                raise ValueError("缺少 text 或 image_path")
            if raw is not None:
                if index >= len(raw):
                    raise ValueError("原始数据缺少该行")
                source = raw[index]
                if item["topic"] == source.get("topic"):
                    matched += 1
                fields = (set(source) | set(item)) - {"core_narrative"}
                diff = sorted(k for k in fields if k not in source or k not in item or source[k] != item[k])
                if diff:
                    raise ValueError(f"原始字段或顺序不一致 {diff}")
                exact += 1
            counts[topic]["n"] += 1
            counts[topic][f"label_{truth}"] += 1
            counts[topic]["empty_narratives"] += int(absent)
            verified.append((topic, truth))
        except ValueError as error:
            issues.append(dict(index=index, error=str(error)))
    by_topic = {}
    for topic, values in sorted(counts.items(), key=lambda pair: (-pair[1]["n"], pair[0])):
        by_topic[topic] = {k: values[k] for k in ("n", "label_0", "label_1", "empty_narratives")}
    report = dict(
        split=split, n_annotated=len(items), n_original=len(raw) if raw is not None else None,
        original_compared=raw is not None, same_topic=matched if raw is not None else None,
        same_original_fields=exact if raw is not None else None,
        original_fields_verified=raw is not None and not issues,
        n_topics=len(by_topic), by_topic=by_topic,
        empty_narratives=len(missing), empty_narrative_indices=missing, issues=issues,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    dest = output_dir / f"{split}_topic_audit.json"
    write_json(dest, report)
    if issues:
        raise ValueError(f"[{split}] 数据核验失败，详情见 {dest}")
    status = f"原始字段逐条一致 {exact}/{len(items)}" if raw is not None else "未提供原始文件，直接使用叙事版 topic"
    print(f"[{split}] {status}，领域 {len(by_topic)} 个，叙事为空 {len(missing)} 条。")
    print(json.dumps({k: v["n"] for k, v in by_topic.items()}, ensure_ascii=False))
    return items, verified


def last_test_rows(path, expected_epoch):
    epoch, rows = 0, []
    with Path(path).open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"第 {number} 行预测格式错误")
            if record.get("split") != "test":
                continue
            current = record.get("epoch")
            if type(current) is not int or current < 1:
                raise ValueError(f"第 {number} 行 epoch 无效")
            if current > epoch:
                epoch, rows = current, []
            if current == epoch:
                rows.append(record)
    if not rows:
        raise ValueError("没有找到测试预测")
    if expected_epoch is not None and expected_epoch != epoch:
        raise ValueError(f"需要第 {expected_epoch} 轮，文件中的最后测试轮次为 {epoch}")
    return epoch, rows


def evaluate_last(json_path, output_dir, predictions, expected_epoch=None, log=None, fake_label=0, raw_path=None):
    from sklearn.metrics import accuracy_score, f1_score

    output_dir = Path(output_dir)
    items, verified = verify_topics(json_path, output_dir, raw_path=raw_path, fake_label=fake_label)
    epoch, rows = last_test_rows(predictions, expected_epoch)
    if len(rows) != len(items):
        raise ValueError(f"预测数 {len(rows)} 与测试样本数 {len(items)} 不同")
    seen = set()
    groups = defaultdict(list)
    for row in rows:
        i = row.get("index")
        if type(i) is not int or not 0 <= i < len(items) or i in seen:
            raise ValueError(f"重复或无效的测试下标 {i!r}")
        seen.add(i)
        item = items[i]
        topic, truth = verified[i]
        if label(row.get("label"), fake_label) != truth or clean_topic(row.get("topic")) != topic:
            raise ValueError(f"测试下标 {i} 标签或领域不一致")
        if sample_key(item["text"], item["image_path"]) != row.get("sample_key"):
            raise ValueError(f"测试下标 {i} 正文或图片路径与推理时不一致")
        prob = row.get("prob")
        if type(prob) not in (int, float) or not math.isfinite(prob) or not 0 <= prob <= 1:
            raise ValueError(f"测试下标 {i} 的概率无效")
        pred = int(prob >= 0.5)
        if row.get("pred") != pred:
            raise ValueError(f"测试下标 {i} 的预测和概率不一致")
        groups[topic].append((truth, pred))

    print(f"第 {epoch} 轮测试集，正类 1，阈值 0.5")
    print("Topic\tN\tAccuracy\tF1")
    metrics = {}
    for topic, pairs in sorted(groups.items(), key=lambda pair: (-len(pair[1]), pair[0])):
        labels, preds = zip(*pairs)
        accuracy = float(accuracy_score(labels, preds))
        f1 = float(f1_score(labels, preds, pos_label=1, zero_division=0))
        metrics[topic] = dict(n=len(labels), accuracy=accuracy, f1=f1)
        print(f"{topic}\t{len(labels)}\t{accuracy:.4f}\t{f1:.4f}")
        if log:
            log.inference("topic", epoch=epoch, split="test", topic=topic, **metrics[topic])
    result = dict(epoch=epoch, n_test=len(items), positive_label=1, fake_label=fake_label,
                  threshold=0.5, by_topic=metrics)
    for folder in ([output_dir, log.path] if log else [output_dir]):
        write_json(folder / "test_by_topic.json", result)
        with (folder / "test_by_topic.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=("topic", "n", "accuracy", "f1"))
            writer.writeheader()
            writer.writerows(dict(topic=topic, **values) for topic, values in metrics.items())
    print(f"已保存 {output_dir / 'test_by_topic.csv'}")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / (os.getenv("DATA_DIR") or "data/finefake"))
    parser.add_argument("--output-dir", type=Path, default=ROOT / (os.getenv("OUTPUT_DIR") or "outputs/finefake"))
    parser.add_argument("--test-json", type=Path)
    parser.add_argument("--raw-json", type=Path)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--expected-epoch", type=int)
    parser.add_argument("--fake-label", type=int, choices=(0, 1), default=0)
    parser.add_argument("--check-all", action="store_true")
    args = parser.parse_args()
    if args.check_all and (args.test_json or args.raw_json or args.predictions):
        parser.error("--check-all 仅用于检查整个数据目录")
    path = args.test_json or args.data_dir / "annotated" / "test.json"
    try:
        if args.predictions:
            evaluate_last(path, args.output_dir, args.predictions, expected_epoch=args.expected_epoch,
                          raw_path=args.raw_json, fake_label=args.fake_label)
        elif args.check_all:
            for split in SPLITS:
                verify_topics(args.data_dir / "annotated" / f"{split}.json", args.output_dir,
                              split=split, fake_label=args.fake_label)
        else:
            verify_topics(path, args.output_dir, raw_path=args.raw_json, fake_label=args.fake_label)
    except (OSError, ValueError, ImportError) as error:
        raise SystemExit(str(error)) from None


if __name__ == "__main__":
    main()
