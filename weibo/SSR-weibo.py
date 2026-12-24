import argparse
import json
import os
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / Path(os.environ.get("DATA_DIR") or "data/weibo").expanduser()
SPLITS = ("train", "val", "test")
MODEL = "iic/multi-modal_clip-vit-large-patch14_336_zh"
REVISION = "v1.0.1"


def encode(records, image_dir, model, *, split, strict_images=False):
    import torch
    from PIL import Image
    from tqdm import tqdm

    features = []
    for index, row in enumerate(tqdm(records, desc=f"CLIP {split}")):
        path = image_dir / str(row["image"])
        try:
            with Image.open(path) as source:
                image = source.convert("RGB")
        except (OSError, ValueError) as exc:
            message = f"[{split}] 下标 {index} 无法读取图片 {path}"
            if strict_images:
                raise ValueError(message) from exc
            print(f"警告：{message}，跳过此样本。", file=sys.stderr)
            features.append(None)
            continue

        with torch.no_grad():
            img = model.forward({"img": image})["img_embedding"]
            txt = model.forward({"text": [row["text"]]})["text_embedding"]
        features.append((img.squeeze().cpu().numpy(), txt.squeeze().cpu().numpy()))
    return features


def build_results(query_data, train_data, query_embeddings, train_embeddings, *, split, top_k=6):
    import numpy as np

    if len(query_data) != len(query_embeddings) or len(train_data) != len(train_embeddings):
        raise ValueError("CLIP 样本数和特征数不一致")
    if top_k < 1:
        raise ValueError("top_k 必须大于 0")
    q_idx = [i for i, pair in enumerate(query_embeddings) if pair is not None]
    t_idx = [i for i, pair in enumerate(train_embeddings) if pair is not None]
    if not q_idx or not t_idx:
        raise ValueError(f"[{split}] 查询集或训练集没有可用的图文特征")

    def similarity(modality):
        query = np.stack([query_embeddings[i][modality] for i in q_idx])
        train = np.stack([train_embeddings[i][modality] for i in t_idx])
        return np.dot(query, train.T)

    scores = 0.5 * similarity(0) + 0.5 * similarity(1)
    train_position = {original: pos for pos, original in enumerate(t_idx)}
    results = []
    for i, row in zip(q_idx, scores):
        if not np.isfinite(row).all():
            raise ValueError(f"[{split}] 下标 {i} 的相似度包含非有限值")
        available = len(t_idx)
        if split == "train" and i in train_position:
            row[train_position[i]] = -np.inf
            available -= 1
        if not available:
            raise ValueError("训练集检索排除自身后无候选，至少需要两条有效训练样本")
        k = min(top_k, available)
        best = np.argpartition(row, -k)[-k:]
        ranked = best[np.argsort(row[best])[::-1]]
        refs = []
        for pos in ranked:
            j = t_idx[pos]
            refs.append({"index": j, "id": train_data[j]["id"], "score": float(row[pos])})
        results.append({
            "query_sample": {"index": i, "id": query_data[i]["id"]},
            "similar_ref_samples": refs,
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
            for row in records:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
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
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--split", choices=(*SPLITS, "all"), default="all")
    parser.add_argument("--dry-run", action="store_true", help="只检查文件路径")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已有输出，默认跳过")
    parser.add_argument("--image-dir", type=Path, help="默认使用数据目录下的 images/")
    parser.add_argument("--model", default=MODEL, help="ModelScope 模型名称或本地模型目录")
    parser.add_argument("--revision", default=REVISION, help="ModelScope 模型版本")
    parser.add_argument("--top-k", type=int, default=6, help="每条查询最多保留的训练样本数")
    parser.add_argument("--strict-images", action="store_true", help="遇到无法打开的图片立即停止，默认警告并跳过")
    args = parser.parse_args()
    splits = SPLITS if args.split == "all" else (args.split,)
    if args.top_k < 1:
        parser.error("--top-k 必须大于 0")
    image_dir = args.image_dir or args.data_dir / "images"
    annotated = args.data_dir / "annotated"
    out = args.data_dir / "retrieval" / "clip"
    train_path = annotated / "train.json"
    jobs = [(s, annotated / f"{s}.json", out / f"{s}.jsonl") for s in splits]
    jobs = plan_jobs(jobs, args, extra_inputs=(train_path,))
    if not jobs:
        return

    train = read_records(train_path, required=("id", "text", "image"))
    from modelscope.pipelines import pipeline
    from modelscope.utils.constant import Tasks

    model = pipeline(task=Tasks.multi_modal_embedding, model=args.model, model_revision=args.revision)
    reference = encode(train, image_dir, model, split="train", strict_images=args.strict_images)
    for split, source, target in jobs:
        if split == "train":
            data, features = train, reference
        else:
            data = read_records(source, required=("id", "text", "image"))
            features = encode(data, image_dir, model, split=split, strict_images=args.strict_images)
        results = build_results(data, train, features, reference, split=split, top_k=args.top_k)
        write_records(target, results, overwrite=args.overwrite)
        print(f"[{split}] 有效查询 {len(results)}/{len(data)}，参考集 train")


if __name__ == "__main__":
    main()
