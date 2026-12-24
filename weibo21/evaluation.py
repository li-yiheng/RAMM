import argparse
import csv
import json
import math
import os
import re
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
IMAGE_PATH = re.compile(r"""[^\s\[\];,|'"(){}]+?\.(?:jpe?g|png|bmp|webp|gif)""", re.I)


def text(value):
    return "" if value is None else str(value).strip()


def identifier(value):
    result = text(value)
    if not result or result.lower() in {"nan", "null", "none"}:
        raise ValueError("样本 ID 为空")
    if re.fullmatch(r"[0-9]+\.0+", result):
        return result.split(".")[0]
    return result


def binary(value):
    if text(value) not in {"0", "1", "0.0", "1.0"}:
        raise ValueError(f"标签必须为 0 或 1，收到 {value!r}")
    return int(float(value))


def image_key(path):
    parts = text(path).replace("\\", "/").split("/")
    folder = parts[-2] if len(parts) > 1 else ""
    return (folder if folder in ("rumor_images", "nonrumor_images") else "", parts[-1])


def compare_image(selected, cell):
    paths = IMAGE_PATH.findall(text(cell).replace("\\", "/"))
    if not paths:
        empty = {"", "nan", "none", "null"}
        return text(cell).lower() in empty and text(selected).lower() in empty, 0, False
    folder, name = image_key(selected)
    for i, candidate in enumerate(paths):
        other_folder, other_name = image_key(candidate)
        if name == other_name and (folder == other_folder or not folder or not other_folder):
            return True, len(paths), i > 0
    return False, len(paths), False


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_csv(path, records):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def excel_rows(path):
    from openpyxl import load_workbook

    book = load_workbook(path, read_only=True, data_only=True)
    try:
        stream = book.worksheets[0].iter_rows(values_only=True)
        header = [text(value).lower() for value in next(stream, ())]
        if not header:
            raise ValueError("原始 XLSX 工作表为空")
        if not header[0]:
            header[0] = "unnamed: 0"
        id_names = ("id", "mid", "weibo_id", "微博id", "idx", "index", "编号", "序号", "unnamed: 0")
        id_name = next((key for key in id_names if key in header), None)
        columns = (id_name, "label", "content", "image", "category")
        if any(not key or header.count(key) != 1 for key in columns):
            raise ValueError(f"需要唯一的 ID 或首列索引、label、content、image、category，当前列为 {header}")
        positions = [header.index(key) for key in columns]
        rows = []
        for line, values in enumerate(stream, 2):
            if not any(text(v) for v in values):
                continue
            key, label, body, image, category = [values[i] if i < len(values) else None for i in positions]
            rows.append(dict(line=line, id=key, label=label, text=body, image=image, category=category))
        return rows
    finally:
        book.close()


def index_rows(records, source, issues):
    lookup = {}
    for i, row in enumerate(records):
        if not isinstance(row, dict):
            issues.append({"source": source, "index": i, "error": "样本格式错误"})
            continue
        position = row["line"] if source == "XLSX" else i
        try:
            key = identifier(row.get("id"))
            if key in lookup:
                raise ValueError(f"重复 ID {key}")
            lookup[key] = (position, row)
        except ValueError as error:
            issues.append({"source": source, "index": position, "error": str(error)})
    return lookup


def verified_mapping(json_path, output_dir, xlsx_path=None):
    json_path, output_dir = Path(json_path), Path(output_dir)
    xlsx_path = Path(xlsx_path) if xlsx_path else json_path.parent.parent / "original" / "test.xlsx"
    with json_path.open(encoding="utf-8-sig") as stream:
        items = json.load(stream)
    if not isinstance(items, list) or not items:
        raise ValueError("测试 JSON 应为非空数组")
    rows = excel_rows(xlsx_path)
    issues, verified = [], []
    lookup = index_rows(rows, "XLSX", issues)
    queries = index_rows(items, "JSON", issues)
    counts = Counter()
    for key in lookup.keys() - queries.keys():
        issues.append(dict(id=key, xlsx_row=lookup[key][0], error="JSON 缺少此 ID"))
    for key, (i, item) in queries.items():
        if key not in lookup:
            issues.append(dict(id=key, json_index=i, error="XLSX 缺少此 ID"))
            continue
        line, row = lookup[key]
        errors = []
        category = text(row["category"])
        if category.lower() in {"", "none", "nan", "null"}:
            errors.append("原始 category 为空")
        try:
            label = binary(item.get("label"))
            if label != binary(row["label"]):
                errors.append("label 不一致")
        except ValueError as error:
            errors.append(str(error))
        body = text(item.get("text"))
        if body != text(row["text"]):
            errors.append("正文不一致")
        image_ok, image_count, later_image = compare_image(item.get("image"), row["image"])
        if not image_ok:
            errors.append("图片不在该行候选列表中")
        if not body and not image_count:
            errors.append("缺少可用于核验的正文和图片")
        if errors:
            issues.append(dict(id=key, json_index=i, xlsx_row=line, errors=errors))
            continue
        counts["multiple_images"] += int(image_count > 1)
        counts["nonfirst_images"] += int(later_image)
        counts["no_image"] += int(image_count == 0)
        verified.append(dict(json_index=i, xlsx_row=line, id=key, label=label, category=category))
    distribution = Counter(row["category"] for row in verified)
    complete = not issues and len(verified) == len(items) == len(rows)
    report = dict(n_json=len(items), n_xlsx=len(rows), n_verified=len(verified), complete=complete,
                  category_counts=dict(distribution.most_common()), **counts, issues=issues)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_file = output_dir / "test_alignment_report.json"
    save_json(report_file, report)
    print(f"原始领域核验通过 {len(verified)}/{len(items)} 条，XLSX 共 {len(rows)} 条。")
    if not complete:
        raise ValueError(f"未通过全量一一核验，停止统计。请检查 {report_file}")
    save_csv(output_dir / "test_origin_verified.csv", verified)
    print("原始领域分布", json.dumps(report["category_counts"], ensure_ascii=False))
    return verified, items


def load_last(predictions, expected_epoch):
    epochs = defaultdict(list)
    with Path(predictions).open(encoding="utf-8-sig") as stream:
        for line, raw in enumerate(stream, 1):
            if not raw.strip():
                continue
            row = json.loads(raw)
            if not isinstance(row, dict):
                raise ValueError(f"预测文件第 {line} 行格式错误")
            if row.get("split") != "test":
                continue
            epoch = row.get("epoch")
            if type(epoch) is not int or epoch < 1:
                raise ValueError(f"预测文件第 {line} 行 epoch 无效")
            epochs[epoch].append(row)
    if not epochs:
        raise ValueError("预测文件没有测试记录")
    epoch = max(epochs)
    if expected_epoch is not None and epoch != expected_epoch:
        raise ValueError(f"需要第 {expected_epoch} 轮预测，文件末轮为 {epoch}")
    issues = []
    result = index_rows(epochs[epoch], "predictions", issues)
    if issues:
        raise ValueError(f"末轮预测 ID 错误 {issues[:3]}")
    return epoch, result


def evaluate_last(json_path, output_dir, predictions, expected_epoch=None, log=None, xlsx_path=None):
    from sklearn.metrics import accuracy_score, f1_score

    output_dir = Path(output_dir)
    mapping, items = verified_mapping(json_path, output_dir, xlsx_path)
    epoch, scores = load_last(predictions, expected_epoch)
    if set(scores) != {row["id"] for row in mapping}:
        raise ValueError(f"第 {epoch} 轮测试预测与测试集 ID 集合不一致")
    groups = defaultdict(list)
    for row in mapping:
        key = row["id"]
        item = items[row["json_index"]]
        prediction = scores[key][1]
        if binary(prediction.get("label")) != row["label"]:
            raise ValueError(f"ID {key} 的预测日志与测试标签不一致")
        if "sample_key" in prediction:
            from runlog import sample_key
            if prediction["sample_key"] != sample_key(item.get("text"), item.get("image")):
                raise ValueError(f"ID {key} 的样本内容与预测时不一致")
        probability = prediction.get("prob")
        if type(probability) not in (float, int) or not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError(f"ID {key} 的概率无效")
        pred = int(probability >= 0.5)
        if "pred" in prediction and binary(prediction["pred"]) != pred:
            raise ValueError(f"ID {key} 的预测类别与概率不一致")
        groups[row["category"]].append((row["label"], pred))

    print(f"第 {epoch} 轮测试集，正类 1，阈值 0.5")
    print("原始领域\t样本量\tAccuracy\tF1")
    by_category = {}
    for name, pairs in sorted(groups.items(), key=lambda pair: (-len(pair[1]), pair[0])):
        labels, preds = zip(*pairs)
        acc = float(accuracy_score(labels, preds))
        f1 = float(f1_score(labels, preds, pos_label=1, zero_division=0))
        by_category[name] = dict(n=len(labels), accuracy=acc, f1=f1)
        print(f"{name}\t{len(labels)}\t{acc:.4f}\t{f1:.4f}")
        if log:
            log.inference("category", epoch=epoch, split="test", category=name, **by_category[name])
    result = dict(epoch=epoch, n_test=len(mapping), positive_label=1, threshold=0.5, by_category=by_category)
    table = [dict(category=k, **v) for k, v in by_category.items()]
    for folder in ([output_dir, log.path] if log else [output_dir]):
        save_json(folder / "test_by_original_category.json", result)
        save_csv(folder / "test_by_original_category.csv", table)
    print(f"领域结果已保存到 {output_dir / 'test_by_original_category.csv'}")
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=ROOT / (os.getenv("DATA_DIR") or "data/weibo21"))
    p.add_argument("--output-dir", type=Path, default=ROOT / (os.getenv("OUTPUT_DIR") or "outputs/weibo21"))
    p.add_argument("--json", type=Path)
    p.add_argument("--xlsx", type=Path)
    p.add_argument("--predictions", type=Path)
    p.add_argument("--expected-epoch", type=int)
    args = p.parse_args()
    json_path = args.json or args.data_dir / "annotated" / "test.json"
    xlsx_path = args.xlsx or args.data_dir / "original" / "test.xlsx"
    try:
        if args.predictions:
            evaluate_last(json_path, args.output_dir, args.predictions,
                          expected_epoch=args.expected_epoch, xlsx_path=xlsx_path)
        else:
            verified_mapping(json_path, args.output_dir, xlsx_path)
    except (ValueError, OSError, KeyError, ImportError) as error:
        raise SystemExit(str(error)) from None


if __name__ == "__main__":
    main()
