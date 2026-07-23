import os
import random

INPUT_FILE = "data.txt"
OUTPUT_FILE = "tokenizer_train_sample.txt"
TARGET_BYTES = 3 * 1024**3

total_size = os.path.getsize(INPUT_FILE)
sample_ratio = min(1.0, TARGET_BYTES / total_size)
print(f"Размер data.txt: {total_size / 1024**3:.2f} GB, беру примерно {sample_ratio*100:.2f}% строк")

written = 0
random.seed(42)

with open(INPUT_FILE, "r", encoding="utf-8") as fin, \
     open(OUTPUT_FILE, "w", encoding="utf-8") as fout:
    for line in fin:
        if not line.strip():
            continue
        if random.random() < sample_ratio:
            fout.write(line)
            written += len(line.encode("utf-8"))
        if written >= TARGET_BYTES:
            break

print(f"Готово: {OUTPUT_FILE}, размер ~{written / 1024**3:.2f} GB")