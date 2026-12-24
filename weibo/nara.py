import argparse
import heapq
import json
import math
import os
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / Path(os.environ.get("DATA_DIR") or "data/weibo").expanduser()
SPLITS = ("train", "val", "test")
MODEL_DIR = ROOT / Path(os.environ.get("MODEL_DIR") or "models").expanduser()
FIELDS = ("id", "core_narrative", "category")
INSTRUCTION = "为这个句子生成表示以用于检索相关文章："


def clean_text(value):
    return "" if value is None else " ".join(str(value).strip().split())


def mean_pooling(hidden, mask):
    expanded = mask.unsqueeze(-1).expand(hidden.size()).float()
    return (hidden * expanded).sum(dim=1) / expanded.sum(dim=1).clamp(min=1e-9)


class BGEEmbedder:
    def __init__(self, model_name, device, max_length):
        import torch
        from modelscope import AutoModel, AutoTokenizer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    def encode(self, data, *, split, batch_size, add_instruction):
        import torch
        import torch.nn.functional as F
        from tqdm import tqdm

        prefix = INSTRUCTION if add_instruction else ""
        texts = [prefix + clean_text(item["core_narrative"]) for item in data]
        embeddings = []
        with torch.no_grad():
            for start in tqdm(range(0, len(texts), batch_size), desc=f"BGE {split}"):
                inputs = self.tokenizer(
                    texts[start:start + batch_size], padding=True, truncation=True,
                    max_length=self.max_length, return_tensors="pt",
                )
                inputs = {name: tensor.to(self.device) for name, tensor in inputs.items()}
                output = self.model(**inputs, return_dict=True)
                vector = mean_pooling(output.last_hidden_state, inputs["attention_mask"])
                embeddings.append(F.normalize(vector, p=2, dim=1).cpu())
        return torch.cat(embeddings, dim=0)


def build_results(query_data, train_data, scores, *, split, k_in=6, k_out=6,
                  exclude_same_id=False):
    if k_in < 0 or k_out < 0 or k_in + k_out == 0:
        raise ValueError("同类和异类候选数必须非负，且不能同时为零")
    if len(scores) != len(query_data):
        raise ValueError("查询数与相似度矩阵行数不匹配")
    ids = [str(row["id"]) for row in train_data]
    categories = [clean_text(row["category"]) for row in train_data]
    results = []
    for i, query in enumerate(query_data):
        qid = str(query["id"])
        category = clean_text(query["category"])
        row = scores[i]
        if len(row) != len(train_data):
            raise ValueError("训练集数量与相似度矩阵列数不匹配")
        if hasattr(row, "tolist"):
            row = row.tolist()
        inside, outside = [], []
        for j, score in enumerate(row):
            if exclude_same_id and ids[j] == qid:
                continue
            if not math.isfinite(score):
                raise ValueError(f"[{split}] 查询 {i} 与训练样本 {j} 的相似度无效")
            bucket = inside if categories[j] == category else outside
            bucket.append((-round(float(score), 10), j))

        def top(candidates, limit):
            return [
                {"index": j, "id": ids[j], "category": categories[j], "score": -negative}
                for negative, j in heapq.nsmallest(limit, candidates)
            ]

        same = top(inside, k_in)
        other = top(outside, k_out)
        results.append({
            "query_sample": {"index": i, "id": qid, "category": category, "split": split},
            "in_domain_ref_samples": same,
            "out_domain_ref_samples": other,
            "similar_ref_samples": same + other,
        })
    return results


def plan_jobs(jobs, args, extra_inputs=()):
    pending = []
    for split, src, dst in jobs:
        if dst.is_file() and not args.overwrite:
            print(f"[{split}] 已有结果，跳过 {dst}")
            continue
        if dst.is_dir() or (dst.is_symlink() and not dst.exists() and not args.overwrite):
            raise SystemExit(f"请先检查输出路径，目录或失效链接无法直接写入 {dst}")
        print(f"[{split}] {src} -> {dst}")
        pending.append((split, src, dst))
    if not pending:
        return []
    inputs = [src for _, src, _ in pending] + list(extra_inputs)
    missing = [str(src) for src in dict.fromkeys(inputs) if not src.is_file()]
    if missing:
        message = "缺少输入文件\n" + "\n".join(missing)
        if not args.dry_run:
            raise SystemExit(message)
        print(message)
    return [] if args.dry_run else pending


def read_records(path, required):
    with Path(path).open(encoding="utf-8-sig") as stream:
        rows = json.load(stream)
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path} 需要非空 JSON 数组")
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"{path} 下标 {i} 不是 JSON 对象")
        missing = [key for key in required if key not in row]
        if missing:
            raise ValueError(f"{path} 下标 {i} 缺少字段 {missing}")
    return rows


def write_records(path, records, *, overwrite=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=f".{path.name}.", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            json.dump(records, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.close()
            if overwrite:
                os.replace(tmp, path)
            else:
                os.link(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    print(f"已保存 {path}")


def main():
    parser = argparse.ArgumentParser()
    default_model = MODEL_DIR / "bge-base-zh-v1.5"
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--split", choices=(*SPLITS, "all"), default="all")
    parser.add_argument("--dry-run", action="store_true", help="只检查文件路径")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已有输出，默认跳过")
    parser.add_argument("--model", default=str(default_model), help="BGE 本地路径或 ModelScope 模型名称")
    parser.add_argument("--device", help="默认优先使用 cuda，否则使用 cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--k-in", type=int, default=6, help="每条查询最多保留的同类候选数")
    parser.add_argument("--k-out", type=int, default=6, help="每条查询最多保留的异类候选数")
    parser.add_argument("--exclude-same-id", action="store_true", help="排除同 ID 候选，默认保留")
    parser.add_argument("--add-instruction", action="store_true", help="为查询和训练集文本都加上检索前缀")
    args = parser.parse_args()
    splits = SPLITS if args.split == "all" else (args.split,)
    if min(args.batch_size, args.max_length) < 1:
        parser.error("--batch-size 和 --max-length 必须大于 0")
    if min(args.k_in, args.k_out) < 0 or args.k_in + args.k_out == 0:
        parser.error("--k-in 和 --k-out 必须非负，且不能同时为零")
    annotated = args.data_dir / "annotated"
    reference_path = annotated / "train.json"
    out = args.data_dir / "retrieval" / "bge"
    jobs = [(s, annotated / f"{s}.json", out / f"{s}.json") for s in splits]
    jobs = plan_jobs(jobs, args, extra_inputs=(reference_path,))
    if not jobs:
        return
    if args.model == str(default_model) and not default_model.is_dir():
        parser.error(f"本地 BGE 目录不存在 {default_model}。可用 --model 指定路径")
    train = read_records(reference_path, required=FIELDS)
    encoder = BGEEmbedder(args.model, args.device, args.max_length)
    options = dict(batch_size=args.batch_size, add_instruction=args.add_instruction)
    reference = encoder.encode(train, split="train", **options)
    for split, src, dst in jobs:
        if split == "train":
            query, vectors = train, reference
        else:
            query = read_records(src, required=FIELDS)
            vectors = encoder.encode(query, split=split, **options)
        rows = build_results(query, train, vectors @ reference.T, split=split,
                             k_in=args.k_in, k_out=args.k_out, exclude_same_id=args.exclude_same_id)
        write_records(dst, rows, overwrite=args.overwrite)
        print(f"[{split}] BGE 查询 {len(rows)} 条，参考集 train")


if __name__ == "__main__":
    main()
