import hashlib
import json
import os
import time
from pathlib import Path


def sample_key(text, image):
    name = str(image or "").replace("\\", "/")
    payload = json.dumps([str(text or ""), name], ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class RunLog:
    def __init__(self, output_dir):
        directory = os.environ.get("RAMM_LOG_DIR")
        if directory:
            self.path = Path(directory)
            self.path.mkdir(parents=True, exist_ok=True)
        else:
            root = Path(output_dir) / "logs"
            tag = time.strftime("%Y%m%d-%H%M%S") + f"-{os.getpid()}"
            suffix = 0
            while True:
                self.path = root / (tag if not suffix else f"{tag}-{suffix}")
                try:
                    self.path.mkdir(parents=True)
                    break
                except FileExistsError:
                    suffix += 1
            print(f"日志目录 {self.path}")

    def _write(self, filename, event, fields):
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        detail = " ".join(f"{key}={value}" for key, value in fields.items())
        with (self.path / filename).open("a", encoding="utf-8") as stream:
            stream.write(f"[{now}] {event} {detail}\n")

    def train(self, event, **fields):
        self._write("train.log", event, fields)

    def inference(self, event, **fields):
        self._write("inference.log", event, fields)

    def predictions(self, epoch, split, dataset, labels, probs):
        indices = dataset.valid_query_indices
        if len(indices) != len(labels) or len(labels) != len(probs):
            raise ValueError("推理记录数量与数据集不一致")
        items = dataset.query_items
        if any(items[i].label != y for i, y in zip(indices, labels)):
            raise ValueError("推理记录标签顺序与数据集不一致")
        with (self.path / "predictions.jsonl").open("a", encoding="utf-8") as stream:
            for i, label, prob in zip(indices, labels, probs):
                record = {
                    "epoch": epoch, "split": split, "index": i, "id": str(items[i].item_id),
                    "topic": items[i].domain,
                    "sample_key": sample_key(items[i].text, items[i].image),
                    "label": label, "prob": prob, "pred": int(prob >= 0.5),
                }
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
