import argparse
import json
import os
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / Path(os.environ.get("DATA_DIR") or "data/finefake").expanduser()
SPLITS = ("train", "val", "test")
MODEL_ID = "princeton-nlp/sup-simcse-roberta-large"
FAILURE_PREFIXES = ("未成功生成核心叙事", "图片字段缺失", "图片文件未找到或无法读取",
                    "文本为空", "处理失败", "api调用失败", "failed to generate",
                    "unable to generate", "api call failed", "error:", "error：", "erro:")


def clean_text(value):
    return " ".join(value.split()) if isinstance(value, str) else ""


def usable_text(value):
    text = clean_text(value)
    return bool(text) and text.lower().strip(" .!?:;：。") not in {
        "n/a", "none", "null", "unknown", "error", "erro", "err", "failed", "failure"
    } and not text.lower().startswith(FAILURE_PREFIXES)


def select_encoding_text(item, text_field="core_narrative", fallback_to_text=False,
                         fallback_field="text"):
    value = item.get(text_field)
    if usable_text(value):
        return clean_text(value), text_field
    if fallback_to_text:
        original = clean_text(item.get(fallback_field))
        if not original:
            raise ValueError(f"Invalid {text_field}, and original {fallback_field} is missing/empty")
        return original, fallback_field
    raise ValueError(f"Invalid/empty {text_field}")


def load_dataset(path, split, text_field="core_narrative", topic_field="topic",
                 skip_invalid=False, fallback_to_text=False, fallback_field="text"):
    if skip_invalid and fallback_to_text:
        raise ValueError("skip_invalid and fallback_to_text are mutually exclusive")
    with open(path, "r", encoding="utf-8-sig") as f:
        data = json.load(f)
    if not isinstance(data, list) or not data:
        raise ValueError(f"{split}: input must be a non-empty JSON array: {path}")
    valid = np.ones(len(data), dtype=bool)
    bad = []
    for i, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"{split}[{i}] is not an object")
        if not isinstance(item.get(topic_field), str) or not clean_text(item[topic_field]):
            raise ValueError(f"{split}[{i}] has missing/empty {topic_field}")
        if not usable_text(item.get(text_field)):
            valid[i] = fallback_to_text
            bad.append(i)
            if fallback_to_text:
                try:
                    select_encoding_text(item, text_field, True, fallback_field)
                except ValueError as exc:
                    raise ValueError(f"{split}[{i}]: {exc}") from exc
    if bad and not skip_invalid and not fallback_to_text:
        raise ValueError(f"{split}: invalid/empty {text_field} at original indices "
                         f"{bad[:20]} (total {len(bad)}). Fix these records, or use "
                         "--skip_invalid to retain their positions with empty retrieval lists; "
                         "or --fallback_to_text to encode the original news text for these rows.")
    print(f"[{split}] rows={len(data)}, to_encode={int(valid.sum())}, "
          f"invalid_narratives={len(bad)}, fallback_to_text={fallback_to_text}", flush=True)
    return data, valid


def sample_id(item, split, index):
    value = item.get("id")
    return str(value) if value is not None and str(value).strip() else f"{split}:{index}"


class SimCSEEmbedder:
    def __init__(self, model_path, device, max_length=256, offline=False):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = device
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=offline)
        self.model = AutoModel.from_pretrained(model_path, local_files_only=offline).to(device)
        self.model.eval()
        self.dimension = self.model.config.hidden_size

    def encode(self, data, valid, text_field, batch_size, split,
               fallback_to_text=False, fallback_field="text"):
        from tqdm import tqdm

        torch = self.torch
        embeddings = np.empty((len(data), self.dimension), dtype=np.float32)
        embeddings[~valid] = 0.0
        indices = np.flatnonzero(valid)
        with torch.inference_mode():
            for start in tqdm(range(0, len(indices), batch_size), desc=f"Encoding {split}"):
                rows = indices[start:start + batch_size]
                texts = [select_encoding_text(data[int(i)], text_field,
                                              fallback_to_text, fallback_field)[0] for i in rows]
                inputs = self.tokenizer(texts, padding=True, truncation=True,
                                        max_length=self.max_length, return_tensors="pt")
                inputs = {key: value.to(self.device) for key, value in inputs.items()}
                output = self.model(**inputs, return_dict=True)
                vectors = getattr(output, "pooler_output", None)
                if vectors is None:
                    raise RuntimeError("Model has no pooler_output. Use the supervised "
                                       "SimCSE checkpoint; do not silently substitute mean pooling.")
                vectors = vectors.float()
                if not torch.isfinite(vectors).all().item() or (vectors.norm(dim=1) <= 1e-12).any().item():
                    raise RuntimeError(f"{split}: non-finite or zero model embeddings")
                vectors = torch.nn.functional.normalize(vectors, p=2, dim=1)
                embeddings[rows] = vectors.cpu().numpy()
        return embeddings


def _keep_best(old_scores, old_indices, block_scores, ref_start, k):
    if k == 0:
        return old_scores, old_indices
    block_indices = np.broadcast_to(
        np.arange(ref_start, ref_start + block_scores.shape[1], dtype=np.int64),
        block_scores.shape,
    )
    scores = np.concatenate((old_scores, block_scores), axis=1)
    indices = np.concatenate((old_indices, block_indices), axis=1)
    if k == 1:
        positions = scores.argmax(axis=1)[:, None]
    else:
        positions = np.lexsort((indices, -scores), axis=1)[:, :k]
    return (np.take_along_axis(scores, positions, axis=1),
            np.take_along_axis(indices, positions, axis=1))


def retrieve(query_embeddings, reference_embeddings, query_topics, reference_topics,
             query_valid=None, reference_valid=None, *, exclude_self=False,
             query_ids=None, reference_ids=None, exclude_same_id=False,
             k_in=3, k_out=1, query_block=128, reference_block=4096,
             device="cpu", show_progress=True):
    nq, nr = len(query_embeddings), len(reference_embeddings)
    if k_in < 0 or k_out < 0 or query_block < 1 or reference_block < 1:
        raise ValueError("k must be nonnegative; block sizes must be positive")
    if nr == 0 or query_embeddings.ndim != 2 or reference_embeddings.ndim != 2:
        raise ValueError("Expected non-empty 2D reference embeddings")
    if query_embeddings.shape[1] != reference_embeddings.shape[1]:
        raise ValueError("Query/reference embedding dimensions differ")
    if exclude_self and nq != nr:
        raise ValueError("Self exclusion requires same training rows and order")
    if len(query_topics) != nq or len(reference_topics) != nr:
        raise ValueError("Topic counts do not match embeddings")
    qvalid = np.ones(nq, dtype=bool) if query_valid is None else np.asarray(query_valid, dtype=bool)
    rvalid = np.ones(nr, dtype=bool) if reference_valid is None else np.asarray(reference_valid, dtype=bool)
    if qvalid.shape != (nq,) or rvalid.shape != (nr,):
        raise ValueError("Validity mask shape mismatch")
    if not rvalid.any():
        raise ValueError("Training reference set has no valid narratives")
    if not np.isfinite(query_embeddings).all() or not np.isfinite(reference_embeddings).all():
        raise ValueError("Embeddings contain non-finite values")
    if exclude_same_id and (query_ids is None or reference_ids is None):
        raise ValueError("exclude_same_id requires both ID lists")
    query_topics, reference_topics = np.asarray(query_topics), np.asarray(reference_topics)
    if exclude_same_id:
        query_ids, reference_ids = np.asarray(query_ids), np.asarray(reference_ids)

    use_cuda = str(device).startswith("cuda")
    if use_cuda:
        import torch

    def to_device(array):
        array = np.ascontiguousarray(array, dtype=np.float32)
        return torch.from_numpy(array).to(device) if use_cuda else array

    result = {}
    for group, k in (("in", k_in), ("out", k_out)):
        result[group] = {
            "indices": np.full((nq, k), -1, dtype=np.int64),
            "scores": np.full((nq, k), -np.inf, dtype=np.float64),
        }
    for qs in range(0, nq, query_block):
        qe = min(qs + query_block, nq)
        qblock = to_device(query_embeddings[qs:qe])
        for rs in range(0, nr, reference_block):
            re = min(rs + reference_block, nr)
            rblock = to_device(reference_embeddings[rs:re])
            scores = qblock @ rblock.T
            if use_cuda:
                scores = scores.cpu().numpy()
            scores = np.round(scores.astype(np.float64), decimals=10)
            eligible = qvalid[qs:qe, None] & rvalid[None, rs:re]
            if exclude_self:
                lo, hi = max(qs, rs), min(qe, re)
                if lo < hi:
                    ids = np.arange(lo, hi)
                    eligible[ids - qs, ids - rs] = False
            if exclude_same_id:
                eligible &= query_ids[qs:qe, None] != reference_ids[None, rs:re]
            same_topic = query_topics[qs:qe, None] == reference_topics[None, rs:re]
            for group, mask, k in (("in", same_topic, k_in), ("out", ~same_topic, k_out)):
                if k == 0:
                    continue
                current = result[group]
                new_scores, new_indices = _keep_best(
                    current["scores"][qs:qe], current["indices"][qs:qe],
                    np.where(eligible & mask, scores, -np.inf), rs, k,
                )
                current["scores"][qs:qe], current["indices"][qs:qe] = new_scores, new_indices
        if show_progress:
            print(f"Retrieved {qe}/{nq}", flush=True)
    return result


def build_results(queries, references, result, split, query_valid, topic_field="topic",
                  query_sources=None, reference_sources=None):
    output = []
    for i, query in enumerate(queries):
        topic = clean_text(query[topic_field])

        def neighbors(group):
            selected = []
            for j, score in zip(result[group]["indices"][i], result[group]["scores"][i]):
                if j < 0 or not np.isfinite(score):
                    continue
                j = int(j)
                ref_topic = clean_text(references[j][topic_field])
                selected.append({"index": j, "id": sample_id(references[j], "train", j),
                                 "split": "train", "topic": ref_topic,
                                 "category": ref_topic, "score": round(float(score), 10)})
                if reference_sources is not None:
                    selected[-1]["embedding_source"] = reference_sources[j]
            return selected

        in_refs, out_refs = neighbors("in"), neighbors("out")
        output.append({
            "query_sample": {"index": i, "id": sample_id(query, split, i),
                             "split": split, "topic": topic, "category": topic},
            "status": "ok" if query_valid[i] else "invalid_narrative",
            "in_domain_ref_samples": in_refs,
            "out_domain_ref_samples": out_refs,
            "similar_ref_samples": in_refs + out_refs,
        })
        if query_sources is not None:
            output[-1]["query_sample"]["embedding_source"] = query_sources[i]
    return output


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as f:
        temp = Path(f.name)
        try:
            json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.close()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)
    print(f"Saved: {path}", flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", "--data_root", type=Path, default=DATA_DIR)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--train_json")
    parser.add_argument("--val_json")
    parser.add_argument("--test_json")
    parser.add_argument("--output_dir", type=Path)
    parser.add_argument("--model_name_or_path", default=MODEL_ID,
                        help="Hugging Face 模型 ID 或完整本地模型目录")
    parser.add_argument("--text_field", default="core_narrative")
    parser.add_argument("--topic_field", default="topic")
    parser.add_argument("--k_in", type=int, default=3)
    parser.add_argument("--k_out", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--similarity_batch_size", type=int, default=128)
    parser.add_argument("--reference_block_size", type=int, default=4096)
    parser.add_argument("--device", default="auto", help="auto、cpu、cuda、cuda:0 等")
    parser.add_argument("--offline", action="store_true")
    invalid_mode = parser.add_mutually_exclusive_group()
    invalid_mode.add_argument("--skip_invalid", action="store_true",
                             help="无效叙事保留原位置，不编码、不作为候选；查询返回空列表")
    invalid_mode.add_argument("--fallback_to_text", action="store_true",
                             help="叙事无效时改用该样本原始 text 编码；所有样本正常参与检索")
    parser.add_argument("--fallback_field", default="text",
                        help="fallback_to_text 使用的原文键，默认 text")
    parser.add_argument("--exclude_same_id", action="store_true",
                        help="额外排除相同 id；默认仅训练集按原始行索引排除自身")
    args = parser.parse_args(argv)
    if not any((args.train_json, args.val_json, args.test_json)):
        for split in SPLITS:
            setattr(args, f"{split}_json", args.data_dir / "annotated" / f"{split}.json")
    elif not args.train_json:
        args.train_json = args.data_dir / "annotated" / "train.json"
    args.output_dir = args.output_dir or args.data_dir / "retrieval" / "simcse"
    if args.fallback_to_text and args.fallback_field == args.text_field:
        parser.error("fallback_field must differ from text_field")
    if min(args.k_in, args.k_out) < 0:
        parser.error("k_in/k_out must be >= 0")
    if min(args.batch_size, args.max_length, args.similarity_batch_size,
           args.reference_block_size) < 1:
        parser.error("Batch sizes, block size and max_length must be positive")
    if args.max_length > 512:
        parser.error("RoBERTa-large supports max_length <= 512")
    if not (args.device in ("auto", "cpu", "cuda") or re_cuda_device(args.device)):
        parser.error("device must be auto/cpu/cuda/cuda:N")
    inputs = [Path(p).resolve() for p in (args.train_json, args.val_json, args.test_json) if p]
    if len(inputs) != len(set(inputs)):
        parser.error("train/val/test must be separate input files")
    outputs = [args.output_dir / "retrieval_metadata.json"]
    for split in SPLITS:
        path = getattr(args, f"{split}_json")
        if path:
            print(f"[{split}] {path} -> {args.output_dir / (split + '.json')}")
            outputs += [args.output_dir / f"{split}.json",
                        args.output_dir / f"{split}_embeddings.npy",
                        args.output_dir / f"{split}_valid_mask.npy"]
    if any(path.resolve() in inputs or path.is_symlink() for path in outputs):
        parser.error("Output paths must not overwrite any input files or links")
    if args.dry_run:
        for path in inputs:
            if not path.is_file():
                print(f"Input file not found: {path}")
        return args
    if not args.overwrite:
        if all(path.is_file() for path in outputs):
            print("Existing results retained. Use --overwrite to regenerate.")
            return None
        if any(path.exists() for path in outputs):
            parser.error("Some outputs already exist. Use a new --output_dir or pass --overwrite.")
    for path in inputs:
        if not path.is_file():
            parser.error(f"Input file not found: {path}")
    return args


def re_cuda_device(value):
    return value.startswith("cuda:") and value[5:].isdigit()


def main(argv=None):
    args = parse_args(argv)
    if args is None or args.dry_run:
        return
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    datasets, valid_masks, input_paths = {}, {}, {}
    for split in SPLITS:
        path = getattr(args, f"{split}_json")
        if path:
            datasets[split], valid_masks[split] = load_dataset(
                path, split, args.text_field, args.topic_field,
                args.skip_invalid, args.fallback_to_text, args.fallback_field)
            input_paths[split] = str(Path(path).resolve())
    if not valid_masks["train"].any():
        raise ValueError("No valid training narratives to use as references")

    import torch
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; use --device cpu")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    print(f"Model={args.model_name_or_path}; device={device}; text={args.text_field}; "
          f"domain={args.topic_field}; pooling=pooler_output; L2=True", flush=True)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    embedder = SimCSEEmbedder(args.model_name_or_path, device, args.max_length, args.offline)
    all_embeddings = {}
    embedding_sources = {}
    for split, data in datasets.items():
        vectors = embedder.encode(data, valid_masks[split], args.text_field, args.batch_size, split,
                                  fallback_to_text=args.fallback_to_text,
                                  fallback_field=args.fallback_field)
        all_embeddings[split] = vectors
        embedding_sources[split] = [
            select_encoding_text(row, args.text_field, args.fallback_to_text, args.fallback_field)[1]
            if valid_masks[split][i] else None for i, row in enumerate(data)
        ]
        np.save(output_dir / f"{split}_embeddings.npy", vectors, allow_pickle=False)
        np.save(output_dir / f"{split}_valid_mask.npy", valid_masks[split], allow_pickle=False)
        print(f"[{split}] saved embeddings: shape={vectors.shape}, dtype={vectors.dtype}", flush=True)
    del embedder
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    train = datasets["train"]
    ref_topics = [clean_text(row[args.topic_field]) for row in train]
    ref_ids = [sample_id(row, "train", i) for i, row in enumerate(train)]
    for split, queries in datasets.items():
        print(f"[{split} -> train] retrieving top-{args.k_in} in-domain / "
              f"top-{args.k_out} out-domain", flush=True)
        result = retrieve(
            all_embeddings[split], all_embeddings["train"],
            [clean_text(row[args.topic_field]) for row in queries], ref_topics,
            valid_masks[split], valid_masks["train"], exclude_self=(split == "train"),
            query_ids=[sample_id(row, split, i) for i, row in enumerate(queries)],
            reference_ids=ref_ids, exclude_same_id=args.exclude_same_id,
            k_in=args.k_in, k_out=args.k_out, query_block=args.similarity_batch_size,
            reference_block=args.reference_block_size, device=device,
        )
        rows = build_results(queries, train, result, split, valid_masks[split], args.topic_field,
                             embedding_sources[split], embedding_sources["train"])
        save_json(output_dir / f"{split}.json", rows)
        missing_in = sum(bool(valid_masks[split][i]) and not row["in_domain_ref_samples"]
                         for i, row in enumerate(rows)) if args.k_in else 0
        missing_out = sum(bool(valid_masks[split][i]) and not row["out_domain_ref_samples"]
                          for i, row in enumerate(rows)) if args.k_out else 0
        print(f"[{split}] no eligible same-domain={missing_in}, other-domain={missing_out}", flush=True)
    save_json(output_dir / "retrieval_metadata.json", {
        "model_name_or_path": args.model_name_or_path, "pooling": "pooler_output",
        "l2_normalized": True, "embedding_dimension": all_embeddings["train"].shape[1],
        "embedding_dtype": "float32", "text_field": args.text_field,
        "topic_field": args.topic_field, "category_is_alias_of_topic": True,
        "max_length": args.max_length, "score": "cosine", "score_decimals": 10,
        "tie_break": "smaller original training index", "index_base": 0,
        "reference_split": "train", "exclude_train_self": True,
        "exclude_same_id": args.exclude_same_id, "k_in": args.k_in, "k_out": args.k_out,
        "input_paths": input_paths,
        "invalid_text_mode": "original_text" if args.fallback_to_text else ("skip" if args.skip_invalid else "error"),
        "fallback_field": args.fallback_field if args.fallback_to_text else None,
        "fallback_indices": {
            split: [i for i, source in enumerate(sources) if source == args.fallback_field]
            if args.fallback_to_text else [] for split, sources in embedding_sources.items()
        },
        "flagged_original_indices": {
            split: [i for i, row in enumerate(data) if not usable_text(row.get(args.text_field))]
            for split, data in datasets.items()
        },
        "invalid_indices": {split: np.flatnonzero(~mask).tolist() for split, mask in valid_masks.items()},
        "row_mapping": "embedding row and retrieval query index equal original JSON list index",
    })


if __name__ == "__main__":
    main()
