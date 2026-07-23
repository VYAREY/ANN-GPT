# 🧠 ANN GPT

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red)
![Build](https://img.shields.io/badge/Build-Custom-lightgrey)
![Status](https://img.shields.io/badge/Status-Active-orange)

[English](#-english-description) | [Русский](#-описание-на-русском)

---

## 🇬🇧 English Description

**ANN GPT** is a decoder-only GPT-style transformer built completely from scratch in **PyTorch** — no pre-built LLM frameworks, just the raw architecture, training loop, and data pipeline written by hand.

The goal of the project is to go through the entire lifecycle of a language model: designing the transformer block, building a byte-level tokenizer, assembling and cleaning a large text corpus, and writing a memory-efficient training loop that can actually run on consumer hardware.

The model is currently trained on a large Russian-language text corpus and can hold a conversation using `<user>` / `<assistant>` markers.

> 📸 **Result:** the model generates coherent Russian text and responds to prompts in a chat-like format, using nucleus sampling and repetition penalty to keep output varied and readable.

### ✨ Features

- Custom **causal self-attention** using `scaled_dot_product_attention` (Flash-Attention kernel under the hood) instead of a manually computed mask
- **SwiGLU** feed-forward layers (instead of plain ReLU MLP)
- **Pre-norm** transformer blocks with residual connections for stable deep training
- **Weight tying** between the embedding and output head
- **Gradient checkpointing** to cut VRAM usage on consumer GPUs
- **Byte-level BPE tokenizer** (GPT-2 style) trained with HuggingFace `tokenizers` (Rust backend, fast)
- Custom **multi-stage data cleaning pipeline** for building the training corpus: regex filters for 18+/NSFW content, gambling and ad spam, structural spam heuristics, and an ML classifier (fastText) that retrains on its own rejected examples
- Streamed, memmap-based data loading (`np.memmap` + random sampling) so the corpus never has to fit in RAM
- **Mixed-precision (bf16) training** with fused AdamW, gradient accumulation, gradient clipping, cosine LR schedule with warmup, validation loss tracking, and early stopping
- Full **checkpoint/resume** support — training can be interrupted and continued without losing optimizer or scheduler state
- **Text generation** with temperature, top-p (nucleus) sampling, and repetition penalty

### 🛠️ Tech Stack

| Category | Tools |
|---|---|
| Language | Python |
| Deep Learning | PyTorch |
| Tokenization | HuggingFace `tokenizers` |
| Data collection | `huggingface_hub`, `pyarrow` |
| Data quality | `fasttext` (custom classifier), regex-based filters |
| Numerics / storage | `numpy` (memmap binary token files) |
| Training UI | `rich` |

### 📂 Project Structure

```
model.py             — GPT architecture (attention, FFN, transformer blocks)
train.py             — training loop, tokenizer training, checkpointing
download_dataset.py  — corpus collection and cleaning pipeline
sample.py            — samples a subset of the corpus for tokenizer training
explore.py           — interactive chat / generation script
converter.py          — encoding converter (cp1251 → utf-8) for extra text sources
```

### 🚀 How to Use

```bash
# 1. Clone the repository
git clone https://github.com/ENC3LL/ANN-GPT
cd ANN-GPT

# 2. Install dependencies
pip install torch numpy tokenizers rich huggingface_hub pyarrow fasttext

# 3. Build the training corpus
python download_dataset.py

# 4. Sample a subset for tokenizer training
python sample.py

# 5. Train the model (tokenizer is trained automatically on first run)
python train.py

# 6. Chat with the trained model
python explore.py
```

### 📊 BETA → Final: what changed

A short summary of the journey from the first working version (BETA) to the current model:

- **Attention:** manual `nn.MultiheadAttention` + recomputed mask → fused `c_attn` projection + `scaled_dot_product_attention`
- **Feed-forward:** plain ReLU MLP → SwiGLU
- **Normalization:** post-norm → pre-norm
- **Memory:** no memory optimization → gradient checkpointing + memmap-based streaming data loading
- **Tokenizer:** pure-Python BPE → HuggingFace byte-level BPE (GPT-2 scale vocabulary)
- **Data collection:** a ready-made dialogue dataset from HuggingFace → a custom web-corpus pipeline with regex filters, structural heuristics, and a self-retraining ML classifier
- **Training loop:** constant LR, full-precision, per-epoch checkpoint only → bf16 mixed precision, gradient accumulation, cosine LR schedule with warmup, validation tracking, early stopping, and full resumable state (model + optimizer + scheduler)
- **Generation:** plain temperature sampling → temperature + top-p + repetition penalty

Overall, the project moved from a reference-quality implementation built to understand how a transformer works, to a small production-style pretraining pipeline: custom corpus, multi-stage data cleaning, memory-efficient training, and a proper train/validation loop.

---

## 🇷🇺 Описание на русском

**ANN GPT** — decoder-only трансформер в стиле GPT, написанный полностью с нуля на **PyTorch**: без готовых LLM-фреймворков, только архитектура, обучающий цикл и пайплайн данных, собранные вручную.

Цель проекта — пройти весь путь языковой модели самому: спроектировать блок трансформера, собрать байтовый токенайзер, составить и очистить большой текстовый корпус, написать эффективный по памяти обучающий цикл, который реально запускается на домашнем железе.

Модель обучена на большом русскоязычном текстовом корпусе и умеет вести диалог с помощью маркеров `<user>` / `<assistant>`.

> 📸 **Результат:** модель генерирует связный русский текст и отвечает на промпты в формате чата, используя nucleus sampling и repetition penalty для разнообразного и читаемого вывода.

### ✨ Возможности

- Собственный **causal self-attention** на `scaled_dot_product_attention` (Flash-Attention ядро под капотом) вместо ручной маски
- **SwiGLU** вместо обычного ReLU MLP
- **Pre-norm** блоки трансформера с residual-связями для стабильного обучения на глубоких сетях
- **Weight tying** между embedding и выходным слоем
- **Gradient checkpointing** для экономии VRAM на потребительских GPU
- **Байтовый BPE-токенайзер** (GPT-2 style), обученный через HuggingFace `tokenizers` (Rust, быстро)
- Собственный **многоступенчатый пайплайн очистки данных**: regex-фильтры на 18+/NSFW-контент, азартные игры и рекламный спам, структурные эвристики, а также ML-классификатор (fastText), который дообучается на собственных отбракованных примерах
- Потоковая, memmap-based загрузка данных (`np.memmap` + случайная выборка) — корпус не обязан помещаться в оперативную память
- **Обучение в смешанной точности (bf16)** с fused AdamW, gradient accumulation, gradient clipping, cosine LR schedule с warmup, отслеживанием валидационного лосса и ранней остановкой
- Полноценное **сохранение и восстановление чекпоинтов** — обучение можно прервать и продолжить без потери состояния оптимайзера и расписания LR
- **Генерация текста** с температурой, top-p (nucleus) sampling и repetition penalty

### 🛠️ Стек технологий

| Категория | Инструменты |
|---|---|
| Язык | Python |
| Deep Learning | PyTorch |
| Токенизация | HuggingFace `tokenizers` |
| Сбор данных | `huggingface_hub`, `pyarrow` |
| Качество данных | `fasttext` (собственный классификатор), regex-фильтры |
| Числа / хранение | `numpy` (бинарные memmap-файлы токенов) |
| UI обучения | `rich` |

### 📂 Структура проекта

```
model.py             — архитектура GPT (attention, FFN, блоки трансформера)
train.py             — обучающий цикл, обучение токенайзера, чекпоинты
download_dataset.py  — сбор и очистка корпуса
sample.py            — сэмплирование подвыборки для обучения токенайзера
explore.py           — интерактивный чат / генерация
converter.py          — конвертер кодировок (cp1251 → utf-8) для доп. источников текста
```

### 🚀 Как пользоваться

```bash
# 1. Клонируй репозиторий
git clone https://github.com/ENC3LL/ANN-GPT
cd ANN-GPT

# 2. Установи зависимости
pip install torch numpy tokenizers rich huggingface_hub pyarrow fasttext

# 3. Собери обучающий корпус
python download_dataset.py

# 4. Возьми подвыборку для обучения токенайзера
python sample.py

# 5. Обучи модель (токенайзер обучится автоматически при первом запуске)
python train.py

# 6. Пообщайся с обученной моделью
python explore.py
```

### 📊 BETA → Финал: что изменилось

Краткая сводка пути от первой рабочей версии (BETA) до текущей модели:

- **Attention:** ручной `nn.MultiheadAttention` + пересчёт маски на каждый forward → объединённая `c_attn`-проекция + `scaled_dot_product_attention`
- **FFN:** обычный ReLU MLP → SwiGLU
- **Нормализация:** post-norm → pre-norm
- **Память:** без оптимизаций → gradient checkpointing + потоковая memmap-загрузка данных
- **Токенайзер:** BPE на чистом Python → байтовый BPE от HuggingFace (словарь масштаба GPT-2)
- **Сбор данных:** готовый диалоговый датасет с HuggingFace → собственный пайплайн очистки веб-корпуса с regex-фильтрами, структурными эвристиками и самодообучающимся ML-классификатором
- **Обучение:** константный LR, полная точность, чекпоинт раз в эпоху → bf16, gradient accumulation, cosine LR schedule с warmup, отслеживание валидации, ранняя остановка, полностью восстанавливаемое состояние (модель + оптимайзер + scheduler)
- **Генерация:** обычный sampling по температуре → температура + top-p + repetition penalty

В целом проект прошёл путь от референсной реализации, написанной чтобы понять как устроен трансформер, до небольшого production-style пайплайна предобучения: свой корпус, многоступенчатая очистка данных, эффективное использование памяти и полноценный цикл обучения с валидацией.
