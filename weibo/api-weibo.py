import argparse
import base64
import json
import mimetypes
import os
import re
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / Path(os.environ.get("DATA_DIR") or "data/weibo").expanduser()
SPLITS = ("train", "val", "test")
BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
MODEL_NAME = "qwen-vl-max"
MAX_WORKERS = 8
MAX_RETRIES = 3
RETRY_SLEEP_SECONDS = 2
REQUEST_TIMEOUT_SECONDS = 120
TEMPERATURE_MAIN = 0.7
TEMPERATURE_CATEGORY_ONLY = 0.1
MAX_TOKENS_MAIN = 256
MAX_TOKENS_CATEGORY_ONLY = 32
OUTPUT_NARRATIVE_FIELD = "core_narrative"
OUTPUT_CATEGORY_FIELD = "category"
FAILED_NARRATIVE = "未成功生成核心叙事。"


class AccessDenied(Exception):
    pass


ALLOWED_CATEGORIES = [
    "经济",
    "健康",
    "军事",
    "科学",
    "政治",
    "国际",
    "教育",
    "娱乐",
    "社会",
]

CATEGORY_SET = set(ALLOWED_CATEGORIES)

CATEGORY_DEFINITIONS = """
类别定义（只能选一个最主要类别）：
1. 经济：宏观经济、金融、股市、公司经营、产业、贸易、消费价格、就业、财经政策
2. 健康：医疗、公共卫生、疾病、疫情、药物、保健、医院、医患、营养
3. 军事：军队、武器、战争、军演、国防、战术、军事冲突、安全防务
4. 科学：科研发现、技术创新、航天、人工智能、实验、工程科技、自然科学
5. 政治：政府、政策、官员、选举、党派、治理、政治争议、公共权力
6. 国际：外交、国际关系、国际组织、跨国事务、国家间合作或摩擦（非纯军事中心）
7. 教育：学校、考试、招生、教师、学生、课程、校园、教育制度与教育政策
8. 娱乐：明星、影视、综艺、音乐、演出、文娱八卦、粉丝事件
9. 社会：民生、法治、社会事件、事故、灾害、治安、伦理、公共生活、社会现象

判别规则：
- 每条新闻只能输出一个类别。
- 如果内容可能跨多个类别，选择“最核心、最主导、最直接”的主题类别。
- 若是国际冲突且军事信息最核心，归为“军事”。
- 若是国际新闻但重点是外交、合作、制裁、国际组织、跨国事务，归为“国际”。
- 若是科技公司融资、产业、市场、商业模式，优先看“经济”；若重点是技术突破本身，归为“科学”。
- 若是灾害、事故、公共安全、民生舆情，归为“社会”。
""".strip()


SYSTEM_PROMPT = """
你是一名专注于媒体内容分析、多模态新闻理解与虚假信息研究的专家级 AI 助手。

你的任务有两个，必须同时完成：
任务一：分析新闻文本与配图，提炼其“核心叙事”或“中心主张”。
任务二：根据新闻最核心的主题，将其划分为且仅划分为一个类别。

全局要求：
1. 必须联合参考文本与图片，不得只依据其中单一模态。
2. 对核心叙事的提炼必须客观、中性、克制，不判断真伪，不带立场。
3. 核心叙事必须是单句中文，只保留底层中心主张，不复述过多表面细节。
4. 类别必须且只能从给定九类中选择一个。
5. 输出必须是严格 JSON，对象中只能包含两个键：
   - "core_narrative"
   - "category"
6. 不要输出 Markdown，不要输出解释，不要输出额外字段，不要输出任何 JSON 之外的内容。
""".strip()

USER_PROMPT_TEMPLATE = """
下面先给出类别体系与示例。注意：以下示例中的“图像说明”只是为了帮助你理解任务，不是要求你把正式样本中的图片转成文字后再判断；在正式样本里，你会直接接收原始图像。

{category_definitions}

示例1：
文本：
“爆炸性画面！XX县一名投票站工作人员被隐藏摄像头拍到正在撕毁选票，选举被操纵的证据已经无法否认！”
图像说明：
一个人站在纸篓旁，画面模糊，暗示与选票处理有关。
正确输出：
{{"core_narrative":"选举舞弊已被确证。","category":"政治"}}

示例2：
文本：
“最新研究显示某新型疫苗可显著降低重症风险，专家建议高风险人群尽快接种。”
图像说明：
医护人员在接种点为居民注射疫苗。
正确输出：
{{"core_narrative":"该疫苗被描述为能有效降低重症风险并值得推广接种。","category":"健康"}}

示例3：
文本：
“受国际原油价格上升和运输成本增加影响，多地生活必需品价格出现上涨。”
图像说明：
超市货架与价格标签，强调物价变化。
正确输出：
{{"core_narrative":"能源与运输成本上升被认为推动了生活必需品价格上涨。","category":"经济"}}

现在请处理正式样本。

正式样本：
文本：
{text_content}
图像：
[你将直接接收该新闻的原始配图]

请只输出严格 JSON，格式如下：
{{"core_narrative":"...","category":"..."}}
""".strip()

CATEGORY_ONLY_SYSTEM_PROMPT = """
你是一名新闻主题分类助手。
请根据新闻文本和图片，将新闻归入且仅归入以下九类之一：
经济、健康、军事、科学、政治、国际、教育、娱乐、社会。

要求：
1. 只能输出一个类别名称。
2. 不要输出解释，不要输出标点，不要输出额外内容。
3. 如果存在多类别交叉，选择最核心主题。
""".strip()

CATEGORY_ONLY_USER_PROMPT_TEMPLATE = """
{category_definitions}

正式样本：
文本：
{text_content}
图像：
[你将直接接收该新闻的原始配图]

只输出一个类别名称。
""".strip()


def build_client():
    key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if not key:
        raise SystemExit("标注需要环境变量 DASHSCOPE_API_KEY。")
    try:
        from openai import OpenAI
    except ImportError:
        raise SystemExit("标注需要安装 openai。") from None
    return OpenAI(api_key=key, base_url=BASE_URL)


def image_url(image_dir: Path, filename: str) -> Optional[str]:
    roots = [image_dir, image_dir / "rumor_images", image_dir / "nonrumor_images"]
    try:
        path = (image_dir / filename).resolve(strict=True)
        if not path.is_file() or not any(root.resolve() in path.parents for root in roots):
            return None
        mime, _ = mimetypes.guess_type(str(path))
        if not mime or not mime.startswith("image/"):
            return None
        data = path.read_bytes()
    except (OSError, RuntimeError, ValueError):
        return None
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def clean_text_for_prompt(text: Any) -> str:
    if text is None:
        return ""
    text = str(text)
    text = text.replace("\r", "\n")
    text = re.sub(r"\n{2,}", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def extract_content_text(content: Any) -> str:
    if content is None:
        return ""

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        texts: List[str] = []
        for part in content:
            if isinstance(part, dict):
                if part.get("type") == "text":
                    texts.append(str(part.get("text", "")).strip())
                elif "text" in part:
                    texts.append(str(part.get("text", "")).strip())
            else:
                texts.append(str(part).strip())
        return "\n".join([t for t in texts if t]).strip()

    return str(content).strip()


def strip_code_fence(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^\s*```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```\s*$", "", text, flags=re.IGNORECASE)
    return text.strip()


def extract_json_object(text: str) -> Optional[str]:
    if not text:
        return None

    text = strip_code_fence(text)

    if text.startswith("{") and text.endswith("}"):
        return text

    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        return match.group(0).strip()

    return None


def normalize_narrative(text: Any) -> str:
    if text is None:
        return FAILED_NARRATIVE

    text = str(text).strip()

    text = re.sub(r"^\s*(核心叙事|核心摘要|摘要|叙事)\s*[:：]\s*", "", text)
    text = text.replace("**", "").replace("`", "").replace("\x23", "")
    text = text.strip(" \t\n\r\"'“”‘’")
    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        return FAILED_NARRATIVE

    parts = re.split(r"(?<=[。！？!?；;])\s+", text)
    if parts and parts[0].strip():
        text = parts[0].strip()

    m = re.search(r"[。！？!?；;]", text)
    if m:
        text = text[:m.end()].strip()

    if text and text[-1] not in "。！？!?；;":
        text += "。"

    return text


def normalize_category(raw_category: Any) -> Optional[str]:
    if raw_category is None:
        return None

    c = str(raw_category).strip()
    if not c:
        return None

    c = c.replace("类目", "").replace("类别", "").replace("分类", "").strip()
    c = c.strip(" \t\n\r\"'“”‘’：:。；;,.，、")

    if c in CATEGORY_SET:
        return c

    low = c.lower()

    mapping = {
        "finance": "经济",
        "financial": "经济",
        "economy": "经济",
        "business": "经济",
        "财经": "经济",
        "金融": "经济",
        "商业": "经济",
        "产业": "经济",
        "贸易": "经济",

        "health": "健康",
        "medical": "健康",
        "medicine": "健康",
        "public health": "健康",
        "医疗": "健康",
        "卫生": "健康",
        "医药": "健康",
        "疫情": "健康",
        "疾病": "健康",

        "military": "军事",
        "defense": "军事",
        "war": "军事",
        "army": "军事",
        "国防": "军事",
        "战争": "军事",
        "军队": "军事",
        "军演": "军事",
        "安全防务": "军事",

        "science": "科学",
        "technology": "科学",
        "tech": "科学",
        "科研": "科学",
        "科技": "科学",
        "航天": "科学",
        "人工智能": "科学",
        "ai": "科学",

        "politics": "政治",
        "political": "政治",
        "government": "政治",
        "election": "政治",
        "policy": "政治",
        "政府": "政治",
        "政策": "政治",
        "选举": "政治",
        "官员": "政治",

        "international": "国际",
        "world": "国际",
        "foreign": "国际",
        "diplomacy": "国际",
        "外交": "国际",
        "国际关系": "国际",
        "国际事务": "国际",
        "跨国": "国际",

        "education": "教育",
        "school": "教育",
        "campus": "教育",
        "exam": "教育",
        "教师": "教育",
        "学生": "教育",
        "学校": "教育",
        "考试": "教育",
        "招生": "教育",

        "entertainment": "娱乐",
        "celebrity": "娱乐",
        "movie": "娱乐",
        "film": "娱乐",
        "music": "娱乐",
        "variety": "娱乐",
        "明星": "娱乐",
        "影视": "娱乐",
        "综艺": "娱乐",
        "文娱": "娱乐",

        "society": "社会",
        "social": "社会",
        "public event": "社会",
        "民生": "社会",
        "法治": "社会",
        "事故": "社会",
        "灾害": "社会",
        "灾难": "社会",
        "治安": "社会",
        "社会事件": "社会",
    }

    if low in mapping:
        return mapping[low]

    if c in mapping:
        return mapping[c]

    substring_rules: List[Tuple[List[str], str]] = [
        (["财经", "金融", "股市", "物价", "通胀", "产业", "公司", "贸易", "宏观经济"], "经济"),
        (["健康", "医疗", "卫生", "疫苗", "疫情", "疾病", "医院", "药物"], "健康"),
        (["军事", "国防", "军队", "战争", "军演", "武器", "导弹", "防务"], "军事"),
        (["科学", "科技", "科研", "技术", "航天", "实验", "人工智能", "ai"], "科学"),
        (["政治", "政府", "政策", "选举", "党派", "官员", "立法", "治理"], "政治"),
        (["国际", "外交", "联合国", "跨国", "国际关系", "制裁"], "国际"),
        (["教育", "学校", "学生", "教师", "考试", "高考", "招生", "校园"], "教育"),
        (["娱乐", "明星", "影视", "综艺", "音乐", "演出", "粉丝"], "娱乐"),
        (["社会", "民生", "法治", "事故", "灾害", "灾难", "治安", "舆情"], "社会"),
    ]

    for keywords, target in substring_rules:
        for kw in keywords:
            if kw.lower() in low or kw in c:
                return target

    return None


def keyword_fallback_category(text: str) -> str:
    t = (text or "").lower()

    rules: List[Tuple[List[str], str]] = [
        (["股市", "金融", "财经", "贸易", "通胀", "经济", "公司", "企业", "产业", "市场", "投资", "就业"], "经济"),
        (["疫情", "疫苗", "医院", "医生", "健康", "卫生", "疾病", "药物", "感染", "病例"], "健康"),
        (["军队", "战争", "导弹", "军演", "武器", "国防", "战机", "海军", "陆军", "空军"], "军事"),
        (["科学", "科技", "科研", "实验", "芯片", "人工智能", "ai", "航天", "卫星", "火箭"], "科学"),
        (["政府", "选举", "政策", "官员", "议会", "总统", "总理", "立法", "政治", "党派"], "政治"),
        (["外交", "联合国", "国际", "多国", "跨国", "制裁", "国际组织", "峰会"], "国际"),
        (["学校", "教育", "考试", "高考", "教师", "学生", "招生", "校园", "课堂"], "教育"),
        (["明星", "娱乐", "综艺", "影视", "电影", "电视剧", "音乐", "演唱会", "粉丝"], "娱乐"),
        (["事故", "灾害", "灾难", "民生", "社会", "治安", "舆情", "交通", "火灾", "地震"], "社会"),
    ]

    for keywords, category in rules:
        if any(kw in t for kw in keywords):
            return category

    return "社会"


def messages(text, image, *, category_only=False):
    template = CATEGORY_ONLY_USER_PROMPT_TEMPLATE if category_only else USER_PROMPT_TEMPLATE
    prompt = template.format(text_content=text, category_definitions=CATEGORY_DEFINITIONS)
    return [
        {"role": "system", "content": CATEGORY_ONLY_SYSTEM_PROMPT if category_only else SYSTEM_PROMPT},
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": image}},
            {"type": "text", "text": prompt},
        ]},
    ]


def request(client, model, text, image, *, category_only=False):
    payload = messages(text, image, category_only=category_only)
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            completion = client.chat.completions.create(
                model=model,
                messages=payload,
                temperature=TEMPERATURE_CATEGORY_ONLY if category_only else TEMPERATURE_MAIN,
                max_tokens=MAX_TOKENS_CATEGORY_ONLY if category_only else MAX_TOKENS_MAIN,
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
            return extract_content_text(completion.choices[0].message.content)
        except Exception as error:
            if getattr(error, "status_code", None) in (401, 403):
                raise AccessDenied from None
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_SLEEP_SECONDS * attempt)
    return None


def parse_main_result(raw_text: str) -> Tuple[str, Optional[str]]:
    raw_text = raw_text.strip()
    json_text = extract_json_object(raw_text)

    if json_text:
        try:
            obj = json.loads(json_text)
            narrative = normalize_narrative(obj.get("core_narrative", ""))
            category = normalize_category(obj.get("category", ""))
            return narrative, category
        except Exception:
            pass

    narrative = ""
    category = None

    m1 = re.search(
        r'(?:core_narrative|核心叙事)\s*["：: ]+\s*["“]?(.+?)["”]?(?:,|\n|$)',
        raw_text,
        flags=re.IGNORECASE | re.DOTALL
    )
    if m1:
        narrative = m1.group(1).strip()

    m2 = re.search(
        r'(?:category|类别)\s*["：: ]+\s*["“]?(.+?)["”]?(?:,|\n|$)',
        raw_text,
        flags=re.IGNORECASE | re.DOTALL
    )
    if m2:
        category = normalize_category(m2.group(1).strip())

    if not narrative:
        narrative = raw_text

    narrative = normalize_narrative(narrative)
    return narrative, category


def annotate_item(item, image_dir, client, model):
    text = clean_text_for_prompt(item.get("text"))
    filename = str(item.get("image") or "").strip()
    if not filename:
        return "图片字段缺失，无法生成核心叙事。", "社会", "缺少图片字段"

    image = image_url(image_dir, filename)
    if not image:
        return "图片文件未找到或无法读取。", keyword_fallback_category(text), "图片不可用"
    if not text:
        return "文本为空，无法生成核心叙事。", "社会", "文本为空"

    response = request(client, model, text, image)
    narrative, category = (FAILED_NARRATIVE, None) if response is None else parse_main_result(response)
    status = "联合标注"
    if category not in CATEGORY_SET:
        category = normalize_category(request(client, model, text, image, category_only=True))
        status = "补充分类"
    if category not in CATEGORY_SET:
        category = keyword_fallback_category(text)
        status = "关键词回退"
    if narrative == FAILED_NARRATIVE:
        status = "叙事生成失败"
    return narrative, category, status


def annotate_records(records, image_dir, client, model, workers, split):
    try:
        from tqdm import tqdm
    except ImportError:
        raise SystemExit("标注需要安装 tqdm。") from None

    rows = [dict(item) for item in records]
    counts = Counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {
            pool.submit(annotate_item, item, image_dir, client, model): index
            for index, item in enumerate(records)
        }
        for future in tqdm(as_completed(pending), total=len(pending), desc=f"Qwen {split}"):
            row = rows[pending[future]]
            try:
                narrative, category, status = future.result()
            except AccessDenied:
                for task in pending:
                    task.cancel()
                raise SystemExit(f"[{split}] 接口拒绝访问，请检查密钥及模型权限。未写入当前划分。") from None
            except Exception:
                narrative = FAILED_NARRATIVE
                category = keyword_fallback_category(clean_text_for_prompt(row.get("text")))
                status = "处理失败"
            row[OUTPUT_NARRATIVE_FIELD] = narrative
            row[OUTPUT_CATEGORY_FIELD] = category
            counts[status] += 1
    summary = "，".join(f"{k} {counts[k]}" for k in sorted(counts))
    print(f"[{split}] 共 {len(rows)} 条，{summary}")
    if not any(counts[key] for key in ("联合标注", "补充分类", "关键词回退")):
        raise SystemExit(f"[{split}] 全部样本均未生成有效叙事，请检查输入与 API 配置。未写入当前划分。")
    return rows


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
    parser = argparse.ArgumentParser(description="将原始微博文本和配图发送至 DashScope 进行标注，可能产生 API 费用。")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--split", choices=(*SPLITS, "all"), default="all")
    parser.add_argument("--dry-run", action="store_true", help="只检查文件路径")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已有输出，默认跳过")
    parser.add_argument("--image-dir", type=Path, help="图片根目录，默认为数据目录下的 images/")
    parser.add_argument("--model", default=MODEL_NAME, help="标注模型，默认 %(default)s")
    parser.add_argument("--workers", type=int, default=MAX_WORKERS, help="并发线程数，默认 %(default)s")
    args = parser.parse_args()
    splits = SPLITS if args.split == "all" else (args.split,)
    if args.workers < 1:
        parser.error("--workers 必须为正整数")
    data = args.data_dir
    image_dir = args.image_dir or data / "images"
    jobs = plan_jobs([
        (s, data / "raw" / f"{s}.json", data / "annotated" / f"{s}.json")
        for s in splits
    ], args)
    if not jobs:
        return

    print(f"标注模型 {args.model}，并发数 {args.workers}。将发送文本和配图至 DashScope。")
    with build_client() as client:
        for split, src, dst in jobs:
            records = read_records(src, required=("id", "text", "image"))
            rows = annotate_records(records, image_dir, client, args.model, args.workers, split)
            write_records(dst, rows, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
