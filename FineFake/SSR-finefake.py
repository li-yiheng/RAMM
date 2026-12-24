import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True


def read_json_records(path):
    with open(path, "r", encoding="utf-8-sig") as f:
        if str(path).lower().endswith(".jsonl"):
            return [json.loads(line) for line in f if line.strip()]
        data = json.load(f)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("data", "records", "items", "annotations", "samples"):
            if isinstance(data.get(key), list):
                return data[key]
    raise ValueError(f"Cannot parse records in {path}")


def load_samples(json_path, image_root):
    records = read_json_records(json_path)
    samples, skipped = [], []
    for raw_index, rec in enumerate(records):
        if not isinstance(rec, dict):
            raise ValueError(f"{json_path}: record {raw_index} is not an object")
        text = rec.get("text", rec.get("content", rec.get("caption", "")))
        image = rec.get("image_path", rec.get("image", rec.get("img")))
        label = rec.get("label")
        topic = rec.get("topic", rec.get("category"))
        if image is None or label is None or topic is None:
            skipped.append({"raw_index": raw_index, "reason": "missing image/label/topic"})
            continue
        image = str(image).replace("\\", "/")
        candidates = [image] if os.path.isabs(image) else []
        candidates += [os.path.join(image_root, image.lstrip("/")),
                       os.path.join(image_root, image)]
        resolved = next((p for p in candidates if os.path.isfile(p)), None)
        if resolved is None:
            skipped.append({"raw_index": raw_index, "reason": "image not found",
                            "image_path": image})
            continue
        samples.append({"index": len(samples), "raw_index": raw_index,
                        "text": "" if text is None else str(text),
                        "image_path": os.path.abspath(resolved)})
    if not samples:
        raise ValueError(f"No valid samples in {json_path}")
    print(f"{json_path}: valid={len(samples)}, skipped={len(skipped)}", flush=True)
    return samples, skipped


class RetrievalDataset:
    def __init__(self, samples, preprocess):
        self.samples = samples
        self.preprocess = preprocess

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        rec = self.samples[index]
        try:
            with Image.open(rec["image_path"]) as image:
                image = self.preprocess(image.convert("RGB"))
        except Exception as exc:
            raise RuntimeError(f"Cannot read raw_index={rec['raw_index']}: "
                               f"{rec['image_path']}") from exc
        return image, rec["text"]


def extract_features(samples, model, preprocess, tokenizer, args, split):
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    loader = DataLoader(RetrievalDataset(samples, preprocess),
                        batch_size=args.batchsize, shuffle=False,
                        num_workers=args.num_workers,
                        pin_memory=args.device.startswith("cuda"), drop_last=False)
    image_parts, text_parts = [], []
    model.eval()
    with torch.inference_mode():
        for step, (images, texts) in enumerate(loader):
            images = images.to(args.device, non_blocking=True)
            tokens = tokenizer(list(texts)).to(args.device, non_blocking=True)
            image_features = model.encode_image(images).float()
            text_features = model.encode_text(tokens).float()
            for features in (image_features, text_features):
                if not torch.isfinite(features).all().item():
                    raise ValueError(f"{split}: non-finite CLIP features")
                if (features.norm(dim=-1) <= 1e-12).any().item():
                    raise ValueError(f"{split}: zero CLIP features")
            image_parts.append(F.normalize(image_features, dim=-1).cpu().numpy())
            text_parts.append(F.normalize(text_features, dim=-1).cpu().numpy())
            if step % 50 == 0 or step + 1 == len(loader):
                print(f"[{split}] encode {step + 1}/{len(loader)}", flush=True)
    return np.concatenate(image_parts), np.concatenate(text_parts)


def search_top1(query_image, query_text, ref_image, ref_text,
                exclude_self=False, query_block=256, ref_block=4096,
                device="cpu", verbose=True):
    nq, nr = len(query_image), len(ref_image)
    if query_block <= 0 or ref_block <= 0:
        raise ValueError("Block sizes must be positive")
    if nr == 0 or (exclude_self and nr < 2):
        raise ValueError("Reference set needs >= 2 samples when excluding self")
    if exclude_self and nq != nr:
        raise ValueError("exclude_self requires equal query/reference sizes and order")
    if len(query_text) != nq or len(ref_text) != nr:
        raise ValueError("Image/text sample counts do not match")

    use_cuda = str(device).startswith("cuda")
    if use_cuda:
        import torch

    def to_device(array):
        array = np.ascontiguousarray(array, dtype=np.float32)
        return torch.from_numpy(array).to(device) if use_cuda else array

    best_indices = np.full(nq, -1, dtype=np.int64)
    best_scores = np.full(nq, -np.inf, dtype=np.float32)
    for qs in range(0, nq, query_block):
        qe = min(qs + query_block, nq)
        qi, qt = to_device(query_image[qs:qe]), to_device(query_text[qs:qe])
        rows = np.arange(qe - qs)
        for rs in range(0, nr, ref_block):
            re = min(rs + ref_block, nr)
            ri, rt = to_device(ref_image[rs:re]), to_device(ref_text[rs:re])
            scores = 0.5 * (qi @ ri.T) + 0.5 * (qt @ rt.T)
            if exclude_self:
                lo, hi = max(qs, rs), min(qe, re)
                if lo < hi:
                    if use_cuda:
                        ids = torch.arange(lo, hi, device=device)
                    else:
                        ids = np.arange(lo, hi)
                    scores[ids - qs, ids - rs] = -float("inf")
            if use_cuda:
                values, local_indices = scores.max(dim=1)
                values = values.cpu().numpy()
                local_indices = local_indices.cpu().numpy()
            else:
                local_indices = scores.argmax(axis=1)
                values = scores[rows, local_indices]
            update = values > best_scores[qs:qe]
            best_scores[qs:qe][update] = values[update]
            best_indices[qs:qe][update] = local_indices[update] + rs
        if verbose:
            print(f"retrieval {qe}/{nq}", flush=True)
    if (best_indices < 0).any() or not np.isfinite(best_scores).all():
        raise ValueError("No valid nearest neighbor; check feature values")
    return best_indices, best_scores


def save_results(path, split, query_file, train_file, query_samples, ref_samples,
                 query_features, ref_features, indices, scores, skipped, ref_skipped,
                 args):
    qi, qt = query_features
    ri, rt = ref_features
    results = []
    for i, j in enumerate(indices.tolist()):
        q, r = query_samples[i], ref_samples[j]
        results.append({"query_index": i, "query_raw_index": q["raw_index"],
                        "reference_index": j, "reference_raw_index": r["raw_index"],
                        "similarity": float(scores[i]),
                        "image_similarity": float(qi[i] @ ri[j]),
                        "text_similarity": float(qt[i] @ rt[j]),
                        "query_image": q["image_path"],
                        "reference_image": r["image_path"]})
    payload = {"query_split": split, "query_file": os.path.abspath(query_file),
               "reference_file": os.path.abspath(train_file),
               "index_base": 0, "exclude_self": split == "train",
               "image_weight": 0.5, "text_weight": 0.5,
               "clip_model_name": args.clip_model_name,
               "clip_pretrained": os.path.abspath(args.clip_pretrained),
               "query_count": len(query_samples), "reference_count": len(ref_samples),
               "skipped_query_records": skipped, "skipped_reference_records": ref_skipped,
               "results": results}
    with open(str(path) + ".tmp", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(str(path) + ".tmp", path)
    print(f"Saved: {path}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train_file", default="./FineFake/train.json")
    parser.add_argument("--val_file", default="./FineFake/val.json")
    parser.add_argument("--test_file", default="./FineFake/test.json")
    parser.add_argument("--image_root", default="./FineFake/")
    parser.add_argument("--clip_model_name", default="ViT-B-32")
    parser.add_argument("--clip_local_dir", default=(
        "./pretrained_local/clip/CLIP-ViT-B-32-laion2B-s34B-b79K"))
    parser.add_argument("--clip_pretrained", default=None,
                        help="可选：指定本地权重；默认读取 clip_local_dir 下的 .bin")
    parser.add_argument("--batchsize", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--query_block", type=int, default=256)
    parser.add_argument("--ref_block", type=int, default=4096)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--output_dir", default="./data/finefake/retrieval/clip")
    args = parser.parse_args()
    if min(args.batchsize, args.query_block, args.ref_block) <= 0 or args.num_workers < 0:
        parser.error("batchsize/block sizes must be positive; num_workers must be >= 0")
    args.clip_pretrained = args.clip_pretrained or os.path.join(
        args.clip_local_dir, "open_clip_pytorch_model.bin")
    return args


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if not os.path.isfile(args.clip_pretrained):
        raise FileNotFoundError(f"Local CLIP checkpoint not found: {args.clip_pretrained}")

    import torch
    import open_clip

    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use --device cpu")
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    print(f"device={args.device}", flush=True)

    split_samples, split_skipped = {}, {}
    for split in ("train", "val", "test"):
        split_samples[split], split_skipped[split] = load_samples(
            getattr(args, f"{split}_file"), args.image_root)
    if len(split_samples["train"]) < 2:
        raise ValueError("Training reference set must have at least two valid samples")

    model, _, preprocess = open_clip.create_model_and_transforms(
        args.clip_model_name, pretrained=args.clip_pretrained,
        device=args.device, precision="fp32")
    model.eval()
    tokenizer = open_clip.get_tokenizer(args.clip_model_name)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    reference_features = extract_features(split_samples["train"], model, preprocess,
                                          tokenizer, args, "train")
    for split in ("train", "val", "test"):
        query_features = reference_features if split == "train" else extract_features(
            split_samples[split], model, preprocess, tokenizer, args, split)
        print(f"[{split}] searching in TRAIN reference set", flush=True)
        indices, scores = search_top1(
            *query_features, *reference_features, exclude_self=(split == "train"),
            query_block=args.query_block, ref_block=args.ref_block, device=args.device)
        save_results(output_dir / f"{split}.json", split,
                     getattr(args, f"{split}_file"), args.train_file,
                     split_samples[split], split_samples["train"], query_features,
                     reference_features, indices, scores, split_skipped[split],
                     split_skipped["train"], args)


if __name__ == "__main__":
    main()
