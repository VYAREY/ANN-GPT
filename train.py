import torch

from model import GPT
import os
import time
import numpy as np
import random
import math
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from torch.amp import autocast
from rich.progress import (
    Progress, TextColumn, BarColumn, TaskProgressColumn,
    MofNCompleteColumn, TimeElapsedColumn, TimeRemainingColumn
)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision('high')

# --- гиперпараметры ---
BLOCK_SIZE = 512
BATCH_SIZE = 32
EMBED_DIM = 512
N_HEADS = 8
N_LAYERS = 8
EPOCHS = 20
LR = 3e-4
PATIENCE = 3

ACCUM_STEPS = 4
STEPS_PER_EPOCH = 5000
VAL_STEPS = 200

OPT_STEPS_PER_EPOCH = STEPS_PER_EPOCH // ACCUM_STEPS
TOTAL_OPT_STEPS = EPOCHS * OPT_STEPS_PER_EPOCH

WARMUP_OPT_STEPS = 200
MIN_LR_RATIO = 0.1


def lr_lambda(current_opt_step):
    if current_opt_step < WARMUP_OPT_STEPS:
        return (current_opt_step + 1) / WARMUP_OPT_STEPS
    progress = (current_opt_step - WARMUP_OPT_STEPS) / max(1, TOTAL_OPT_STEPS - WARMUP_OPT_STEPS)
    progress = min(progress, 1.0)
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return MIN_LR_RATIO + (1 - MIN_LR_RATIO) * cosine


def get_batch(data, block_size, batch_size, device):
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([
        torch.from_numpy(data[i: i + block_size].astype(np.int64)) for i in ix
    ])
    y = torch.stack([
        torch.from_numpy(data[i + 1: i + 1 + block_size].astype(np.int64)) for i in ix
    ])
    if device.type == "cuda":
        x = x.pin_memory().to(device, non_blocking=True)
        y = y.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)
    return x, y


@torch.no_grad()
def evaluate(model, val_data, block_size, batch_size, device, vocab_size, n_steps):
    model.eval()
    total_loss = 0.0
    for _ in range(n_steps):
        x, y = get_batch(val_data, block_size, batch_size, device)
        with autocast('cuda', dtype=torch.bfloat16):
            logits = model(x)
            loss = torch.nn.functional.cross_entropy(
                logits.view(-1, vocab_size), y.view(-1)
            )
        total_loss += loss.item()
    model.train()
    return total_loss / n_steps


def main():
    if os.path.exists("tokenizer.json"):
        print("Загружаю токенайзер...")
        tok = Tokenizer.from_file("tokenizer.json")
    else:
        print("Обучаю токенайзер напрямую из файла (потоком)...")
        tok = Tokenizer(BPE(unk_token="<UNK>"))
        tok.pre_tokenizer = ByteLevel()
        trainer = BpeTrainer(
            vocab_size=50257,
            min_frequency=2,
            special_tokens=["<PAD>", "<UNK>", "</w>", "<user>", "<assistant>"]
        )
        tok.train(["tokenizer_train_sample.txt"], trainer)
        tok.save("tokenizer.json")

    vocab_size = tok.get_vocab_size()
    print(f"Словарь: {vocab_size} токенов")

    TRAIN_BIN = "train_ids.bin"
    VAL_BIN = "val_ids.bin"

    if os.path.exists(TRAIN_BIN) and os.path.exists(VAL_BIN):
        print("Найдены токенизированные бинарные файлы. Пропускаю кодирование.")
        train_len = os.path.getsize(TRAIN_BIN) // 2
        val_len = os.path.getsize(VAL_BIN) // 2
        total_tokens = train_len + val_len
        print(f"Токенов всего на диске: {total_tokens:,} (Train: {train_len:,}, Val: {val_len:,})")
    else:
        print("Бинарные файлы не найдены. Начинаю потоковую токенизацию большого файла...")

        chunk_size_bytes = 100 * 1024 * 1024
        VAL_RATIO = 0.05
        random.seed(42)

        train_f = open(TRAIN_BIN, "wb")
        val_f = open(VAL_BIN, "wb")

        train_tokens = 0
        val_tokens = 0
        leftover = ""

        def process_lines(lines):
            nonlocal train_tokens, val_tokens
            if not lines:
                return
            encodings = tok.encode_batch(lines)
            for enc in encodings:
                ids_array = np.array(enc.ids, dtype=np.uint16)
                if random.random() < VAL_RATIO:
                    ids_array.tofile(val_f)
                    val_tokens += len(ids_array)
                else:
                    ids_array.tofile(train_f)
                    train_tokens += len(ids_array)

        with open("data.txt", "r", encoding="utf-8") as f:
            while True:
                chunk = f.read(chunk_size_bytes)
                if not chunk:
                    break

                chunk = leftover + chunk
                last_nl = chunk.rfind("\n")
                if last_nl == -1:
                    leftover = chunk
                    continue
                leftover = chunk[last_nl + 1:]
                chunk = chunk[:last_nl]

                lines = [l for l in chunk.split("\n") if l.strip()]
                process_lines(lines)

                print(f"Обработано... train: {train_tokens:,} токенов | val: {val_tokens:,} токенов")

        if leftover.strip():
            process_lines([l for l in leftover.split("\n") if l.strip()])

        train_f.close()
        val_f.close()

        print(f"Токенизация завершена. Train: {train_tokens:,} токенов, Val: {val_tokens:,} токенов")

    train_data = np.memmap(TRAIN_BIN, dtype=np.uint16, mode='r')
    val_data = np.memmap(VAL_BIN, dtype=np.uint16, mode='r')

    model = GPT(
        vocab_size=vocab_size,
        embed_dim=EMBED_DIM,
        block_size=BLOCK_SIZE,
        n_heads=N_HEADS,
        n_layers=N_LAYERS
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f"Устройство: {device}")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Параметров в модели: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, fused=True)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    os.makedirs("saves", exist_ok=True)

    START_EPOCH = 0
    best_val_loss = float("inf")
    epochs_no_improve = 0
    global_opt_step = 0

    if os.path.exists("saves/checkpoint.pth"):
        print("Найден чекпоинт, продолжаю обучение...")
        checkpoint = torch.load("saves/checkpoint.pth", map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        START_EPOCH = checkpoint['epoch'] + 1
        best_val_loss = checkpoint.get('val_loss', float("inf"))
        epochs_no_improve = checkpoint.get('epochs_no_improve', 0)

        global_opt_step = checkpoint.get('global_opt_step', START_EPOCH * OPT_STEPS_PER_EPOCH)

        if 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        else:

            for _ in range(global_opt_step):
                scheduler.step()

        print(f"Продолжаю с эпохи {START_EPOCH}, global_opt_step={global_opt_step}, "
              f"epochs_no_improve={epochs_no_improve}")

    progress_columns = [
        TextColumn("[red]{task.description}"),
        BarColumn(bar_width=40, complete_style="#ff65c4", finished_style="green"),
        TaskProgressColumn(),
        MofNCompleteColumn(),
        TextColumn("•"),
        TimeElapsedColumn(),
        TextColumn("<"),
        TimeRemainingColumn(),
        TextColumn("• [yellow]{task.fields[speed]}"),
        TextColumn("• [red]loss={task.fields[loss]}"),
        TextColumn("[cyan]lr={task.fields[lr]}"),
        TextColumn("[green]val_loss={task.fields[val_loss]}"),
    ]

    print("Запускаю обучение...")
    with Progress(*progress_columns) as progress:
        for epoch in range(START_EPOCH, EPOCHS):
            model.train()
            task = progress.add_task(
                f"Epoch {epoch + 1}/{EPOCHS}",
                total=STEPS_PER_EPOCH,
                speed="0.00it/s", loss="0.0000", lr=f"{LR:.2e}", val_loss="-"
            )
            start_time = time.time()

            optimizer.zero_grad(set_to_none=True)
            for i in range(STEPS_PER_EPOCH):
                x, y = get_batch(train_data, BLOCK_SIZE, BATCH_SIZE, device)

                with autocast('cuda', dtype=torch.bfloat16):
                    logits = model(x)
                    loss = torch.nn.functional.cross_entropy(
                        logits.view(-1, vocab_size), y.view(-1)
                    )

                (loss / ACCUM_STEPS).backward()

                if (i + 1) % ACCUM_STEPS == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    scheduler.step()
                    global_opt_step += 1
                    optimizer.zero_grad(set_to_none=True)

                elapsed = time.time() - start_time
                speed = (i + 1) / elapsed if elapsed > 0 else 0
                current_lr = optimizer.param_groups[0]['lr']
                progress.update(
                    task, advance=1,
                    speed=f"{speed:.2f}it/s",
                    loss=f"{loss.item():.4f}",
                    lr=f"{current_lr:.2e}"
                )

            val_loss = evaluate(model, val_data, BLOCK_SIZE, BATCH_SIZE, device, vocab_size, VAL_STEPS)
            progress.update(task, val_loss=f"{val_loss:.4f}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                epochs_no_improve = 0
                torch.save(model.state_dict(), "saves/model_best.pth")
            else:
                epochs_no_improve += 1

            ckpt_name = f"saves/epoch{epoch + 1}_val{val_loss:.3f}.pth"
            ckpt_payload = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'global_opt_step': global_opt_step,
                'val_loss': val_loss,
                'epochs_no_improve': epochs_no_improve,
            }
            torch.save(ckpt_payload, ckpt_name)
            torch.save(ckpt_payload, "saves/checkpoint.pth")

            if epochs_no_improve >= PATIENCE:
                print(f"Val loss не улучшается {PATIENCE} эпох подряд, останавливаюсь.")
                break

    torch.save(model.state_dict(), "saves/model.pth")
    print("Обучение завершено. Модель сохранена.")


if __name__ == "__main__":
    main()