import os
import re
import json
import random

os.environ["HF_TOKEN"] = ""

from huggingface_hub import HfApi, hf_hub_download
import pyarrow.parquet as pq
import fasttext

REPO_ID = "HuggingFaceFW/fineweb-2"
SUBSET_PATH = "data/rus_Cyrl/train"
TARGET_GB = 2
OUTPUT_FILE = "data.txt"
REMOVED_LOG_FILE = "removed_blocks.jsonl"
CLASSIFIER_PATH = "spam_classifier.bin"
TARGET_BYTES = TARGET_GB * 1024**3
BATCH_SIZE = 2000
RETRAIN_CLASSIFIER = False
ML_THRESHOLD = 0.7

# ---------------------------------------------------------------------
# REGEX-ФИЛЬТРЫ
# ---------------------------------------------------------------------

DATING_ESCORT = re.compile(
    r"знаком[ссc][ти]тв|интим[\s\-]?услуг|эскорт|прости[тn]у|"
    r"individualk[иi]|досуг\s+москв|путан[аы]|индивидуалк",
    re.IGNORECASE
)
PORN = re.compile(
    r"порн[оo][\-\s]?(видео|сайт|фото)|xxx[\s\-]?видео|секс[\-\s]?чат|"
    r"эротическ(ий|ие|ое)\s+(масс|видео|фото)|18\+\s*(видео|сайт|контент)",
    re.IGNORECASE
)
GAMBLING = re.compile(
    r"казино|букмекер|ставки\s+на\s+спорт|игровые?\s+автомат|"
    r"фриспин|депозит\s+бонус|1xbet|azino|vulkan",
    re.IGNORECASE
)
AD_SPAM = re.compile(
    r"жми\s+сюда|перейти\s+на\s+сайт|купить\s+сейчас\s+со\s+скидк|"
    r"звоните\s+прямо\s+сейчас|заказать\s+звонок|только\s+сегодня\s+скидк|"
    r"регистрируйся\s+и\s+получи|бесплатн(ая|ый)\s+консультаци",
    re.IGNORECASE
)
SPAM_DOMAINS = re.compile(
    r"\.date\b|\.win\b|\.click\b|\.xyz\b(?=.*(?:казино|знаком|интим))",
    re.IGNORECASE
)
PHONE_CTA = re.compile(r"\+?7[\s\-]?\(?9\d{2}\)?[\s\-]?\d{3}[\s\-]?\d{2}[\s\-]?\d{2}")

ALL_PATTERNS = {
    "dating_escort": DATING_ESCORT,
    "porn": PORN,
    "gambling": GAMBLING,
    "ad_spam": AD_SPAM,
    "spam_domain": SPAM_DOMAINS,
}


def structural_spam_score(text: str) -> bool:
    length = len(text)
    if length == 0:
        return False
    if text.count("!") / length > 0.015:
        return True
    if PHONE_CTA.search(text) and AD_SPAM.search(text):
        return True
    return False


# ---------------------------------------------------------------------
# ОБУЧЕНИЕ / ЗАГРУЗКА ML-КЛАССИФИКАТОРА
# ---------------------------------------------------------------------

def build_fasttext_dataset(removed_log=REMOVED_LOG_FILE,
                             clean_file=OUTPUT_FILE,
                             out_train="ft_train.txt",
                             out_valid="ft_valid.txt"):
    spam_lines = []
    with open(removed_log, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            text = obj["text_preview"].replace("\n", " ").strip()
            if text:
                spam_lines.append(f"__label__spam {text}")

    n_spam = len(spam_lines)
    print(f"Негативных примеров: {n_spam}")

    with open(clean_file, "r", encoding="utf-8") as f:
        content = f.read()
    docs = [d.strip() for d in content.split("\n\n") if d.strip()]
    random.shuffle(docs)

    clean_lines = [
        f"__label__clean {doc.replace(chr(10), ' ')[:1000]}"
        for doc in docs[:n_spam]
    ]

    lines = spam_lines + clean_lines
    random.shuffle(lines)
    split = int(len(lines) * 0.9)

    with open(out_train, "w", encoding="utf-8") as f:
        f.write("\n".join(lines[:split]))
    with open(out_valid, "w", encoding="utf-8") as f:
        f.write("\n".join(lines[split:]))

    print(f"train: {split}, valid: {len(lines) - split}")


spam_model = None
if RETRAIN_CLASSIFIER or not os.path.exists(CLASSIFIER_PATH):
    if os.path.exists(REMOVED_LOG_FILE) and os.path.exists(OUTPUT_FILE):
        print("Обучаю ML-классификатор...")
        build_fasttext_dataset()
        spam_model = fasttext.train_supervised(
            input="ft_train.txt", lr=0.5, epoch=25, wordNgrams=2, dim=100, loss="softmax"
        )
        result = spam_model.test("ft_valid.txt")
        print(f"N={result[0]}, precision={result[1]:.3f}, recall={result[2]:.3f}")
        spam_model.save_model(CLASSIFIER_PATH)
    else:
        print("Недостаточно данных для обучения классификатора — работаю только на regex.")
else:
    print("Загружаю существующий классификатор...")
    spam_model = fasttext.load_model(CLASSIFIER_PATH)

def log_removal(log_f, text, reason, pattern=None):
    if pattern is not None:
        match = pattern.search(text)
        if match:
            start = max(0, match.start() - 150)
            end = min(len(text), match.end() + 150)
            preview = text[start:end]
        else:
            preview = text[:300]
    else:
        preview = text[:300]

    log_f.write(json.dumps({
        "reason": reason,
        "matched_context": preview
    }, ensure_ascii=False) + "\n")

def is_garbage_ml(text: str, threshold: float = ML_THRESHOLD):
    if spam_model is None:
        return False, None
    clean_text = text.replace("\n", " ")[:1000]
    labels, probs = spam_model.predict(clean_text)
    label = labels[0].replace("__label__", "")
    prob = probs[0]
    if label == "spam" and prob >= threshold:
        return True, f"ml_spam_{prob:.2f}"
    return False, None


def is_garbage(text):
    if not isinstance(text, str):
        return True, "non_str_type", None
    if len(text) > 200_000:
        return True, "too_long", None
    for reason, pattern in ALL_PATTERNS.items():
        if pattern.search(text):
            return True, reason, pattern
    if structural_spam_score(text):
        return True, "structural_ad_pattern", None
    bad, reason = is_garbage_ml(text)
    return bad, reason, None

def clean_document(text: str, min_len_for_split=3000):
    if len(text) < min_len_for_split:
        bad, reason, pattern = is_garbage(text)
        if bad:
            return None, reason, pattern
        return text, None, None

    paragraphs = text.split("\n")
    kept_paragraphs = []
    any_removed = False

    for para in paragraphs:
        if not para.strip():
            kept_paragraphs.append(para)
            continue
        bad, reason, _ = is_garbage(para)
        if bad:
            any_removed = True
            continue
        kept_paragraphs.append(para)

    cleaned = "\n".join(kept_paragraphs).strip()
    if not cleaned:
        return None, "all_paragraphs_removed", None
    return cleaned, ("partial_removal" if any_removed else None), None

# ---------------------------------------------------------------------
# ОСНОВНОЙ ЦИКЛ СКАЧИВАНИЯ
# ---------------------------------------------------------------------

api = HfApi()
print("Получаю список parquet-шардов...")
files = api.list_repo_tree(REPO_ID, path_in_repo=SUBSET_PATH, repo_type="dataset", recursive=True)
parquet_files = sorted([f for f in files if f.path.endswith(".parquet")], key=lambda f: f.path)

if not parquet_files:
    raise RuntimeError(f"Не нашёл parquet-файлов в {SUBSET_PATH}.")

print(f"Найдено шардов: {len(parquet_files)}")

written_bytes = 0
docs_total = 0
docs_removed = 0

with open(OUTPUT_FILE, "a", encoding="utf-8") as out_f, \
     open(REMOVED_LOG_FILE, "a", encoding="utf-8") as log_f:

    for shard in parquet_files:
        if written_bytes >= TARGET_BYTES:
            break

        print(f"\nСкачиваю шард: {shard.path} ({shard.size / 1024**2:.1f} MB)")
        local_path = hf_hub_download(repo_id=REPO_ID, filename=shard.path, repo_type="dataset")
        parquet_file = pq.ParquetFile(local_path)

        shard_bytes = shard_docs = shard_removed = 0

        for batch in parquet_file.iter_batches(columns=["text"], batch_size=BATCH_SIZE):
            texts = batch.column("text").to_pylist()

            for text in texts:
                if not text:
                    continue
                text = text.strip()
                if not text:
                    continue

                cleaned_text, reason, pattern = clean_document(text)

                if cleaned_text is None:
                    shard_removed += 1
                    log_removal(log_f, text, reason, pattern)
                    continue

                out_f.write(cleaned_text)
                out_f.write("\n\n")
                shard_bytes += len(cleaned_text.encode("utf-8")) + 2
                shard_docs += 1

                if reason == "partial_removal":
                    shard_removed += 1

            del texts, batch
            if written_bytes + shard_bytes >= TARGET_BYTES:
                break

        written_bytes += shard_bytes
        docs_total += shard_docs
        docs_removed += shard_removed
        del parquet_file

        print(f"Сохранено: {shard_docs:,} | Отфильтровано: {shard_removed:,} | Всего: {written_bytes / 1024**3:.2f} GB")

        try:
            os.remove(local_path)
        except OSError:
            pass

print(f"\nГотово. Документов: {docs_total:,} | Отфильтровано: {docs_removed:,} | ~{written_bytes / 1024**3:.2f} GB")
print(f"Лог отбракованных блоков: {REMOVED_LOG_FILE}")