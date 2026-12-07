# Быстрая разметка RoBERTa (fp16 + length bucketing + dynamic padding).
# Результат: исходный CSV + два новых столбца roberta_sentiment / roberta_score.
# Исходные столбцы и порядок строк не меняются.
import hashlib
import json
import os
import platform
import time
from pathlib import Path
from threading import Event, Thread

import numpy as np
import pandas as pd
import psutil
import torch
import transformers
from transformers import AutoModelForSequenceClassification, AutoTokenizer

folder = Path(__file__).resolve().parent
input_path = folder / "unified_before_roberta.csv"
output_path = folder / "roberta_annotations.csv"
annotated_path = folder / "unified_after_roberta.csv"
metrics_path = folder / "roberta_metrics.json"

model_name = "cardiffnlp/twitter-roberta-base-sentiment-latest"
max_length = 512
# Максимум последовательностей в батче и максимум токенов (включая padding).
batch_size = int(os.environ.get("ROBERTA_BATCH_SIZE", "64"))
token_budget = int(os.environ.get("ROBERTA_TOKEN_BUDGET", "16384"))

use_cuda = torch.cuda.is_available()
device = torch.device("cuda:0" if use_cuda else "cpu")


def synchronize():
    if use_cuda:
        torch.cuda.synchronize()


# Измеряю память всего процесса с интервалом 0.1 секунды.
process = psutil.Process()
rss_samples = [process.memory_info().rss / 1024**2]
stop = Event()


def sample_memory():
    while not stop.wait(0.1):
        rss_samples.append(process.memory_info().rss / 1024**2)


sampler = Thread(target=sample_memory, daemon=True)
sampler.start()
if use_cuda:
    synchronize()
    torch.cuda.reset_peak_memory_stats(device)

started = time.perf_counter()

# ---------- Чтение и проверки (как в исходном скрипте) ----------
start = time.perf_counter()
input_sha256 = hashlib.sha256(input_path.read_bytes()).hexdigest()
data = pd.read_csv(input_path, dtype=str, keep_default_na=False)
assert data["record_id"].is_unique, "Повторяются идентификаторы"
assert data["can_annotate"].str.lower().isin(["true", "false"]).all()
assert data["text_clean"].map(
    lambda text: hashlib.sha256(text.encode("utf-8")).hexdigest()
).eq(data["text_sha256"]).all(), "Тексты изменились"
can_annotate = data["can_annotate"].str.lower().eq("true")
texts = data.loc[can_annotate, "text_clean"].tolist()
assert texts and all(text.strip() for text in texts), "Нет текстов для разметки или есть пустые тексты"
read_seconds = time.perf_counter() - start
print("Текстов для разметки:", len(texts), flush=True)

# ---------- Модель: fp16 на GPU, SDPA ----------
start = time.perf_counter()
try:
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True, use_fast=True)
except Exception:
    tokenizer = None
if tokenizer is None or not getattr(tokenizer, "is_fast", False):
    # В кэше нет tokenizer.json/tokenizer_config.json — собираю fast-токенизатор из vocab/merges.
    from transformers import RobertaTokenizerFast

    snapshot = sorted(
        (Path.home() / ".cache/huggingface/hub/models--cardiffnlp--twitter-roberta-base-sentiment-latest/snapshots").glob("*")
    )[-1]
    tokenizer = RobertaTokenizerFast.from_pretrained(str(snapshot), local_files_only=True)
# У RoBERTa pad_id=1.
tokenizer.pad_token_id = 1
tokenizer.padding_side = "right"
load_kwargs = {
    "local_files_only": True,
    "attn_implementation": "sdpa" if use_cuda else "eager",
}
if use_cuda:
    # В transformers 5.x параметр называется dtype, в 4.x — torch_dtype.
    if int(transformers.__version__.split(".")[0]) >= 5:
        load_kwargs["dtype"] = torch.float16
    else:
        load_kwargs["torch_dtype"] = torch.float16
roberta = AutoModelForSequenceClassification.from_pretrained(model_name, **load_kwargs)
roberta.to(device).eval()
synchronize()
model_seconds = time.perf_counter() - start
print("Устройство:", torch.cuda.get_device_name(device) if use_cuda else "CPU", flush=True)

# ---------- Токенизация один раз, без padding ----------
start = time.perf_counter()
encoded = tokenizer(
    texts,
    truncation=True,
    max_length=max_length,
    padding=False,
    return_attention_mask=False,
    return_token_type_ids=False,
)
input_ids = encoded["input_ids"]
lengths = np.fromiter((len(ids) for ids in input_ids), dtype=np.int32, count=len(input_ids))
tokenize_seconds = time.perf_counter() - start
total_tokens = int(lengths.sum())
print(
    f"Токенов: {total_tokens} (среднее {lengths.mean():.1f}, p95 {np.percentile(lengths, 95):.0f}, "
    f"макс {lengths.max()}); токенизация {tokenize_seconds:.2f} с",
    flush=True,
)

# ---------- Инференс: сортировка по длине + батчи по бюджету токенов ----------
order = np.argsort(-lengths, kind="stable")
labels = np.empty(len(texts), dtype=np.int8)
scores = np.empty(len(texts), dtype=np.float32)
pad_id = tokenizer.pad_token_id or 1


def make_batch(indices):
    seqs = [input_ids[i] for i in indices]
    width = max(len(seq) for seq in seqs)
    ids = np.full((len(seqs), width), pad_id, dtype=np.int64)
    mask = np.zeros((len(seqs), width), dtype=np.int64)
    for row, seq in enumerate(seqs):
        ids[row, : len(seq)] = seq
        mask[row, : len(seq)] = 1
    return (
        torch.from_numpy(ids).to(device, non_blocking=True),
        torch.from_numpy(mask).to(device, non_blocking=True),
    )


def run_batch(indices, budget):
    """Возвращает True при успехе; при OOM уменьшает budget и дробит батч."""
    global token_budget
    try:
        ids, mask = make_batch(indices)
        with torch.inference_mode():
            logits = roberta(input_ids=ids, attention_mask=mask).logits
            # softmax во float32 — копейки по времени, зато без потери точности score.
            probs = logits.float().softmax(dim=-1)
            batch_scores, batch_labels = probs.max(dim=-1)
        labels[indices] = batch_labels.cpu().numpy()
        scores[indices] = batch_scores.cpu().numpy()
        del ids, mask, logits, probs, batch_scores, batch_labels
        return True
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        token_budget = max(2048, budget // 2)
        print(f"OOM: уменьшаю бюджет токенов до {token_budget}", flush=True)
        if len(indices) == 1:
            raise
        mid = len(indices) // 2
        run_batch(indices[:mid], token_budget)
        run_batch(indices[mid:], token_budget)
        return True


start = time.perf_counter()
done = 0
i = 0
n = len(order)
while i < n:
    longest = int(lengths[order[i]])
    take = min(batch_size, max(1, token_budget // max(longest, 1)))
    take = min(take, n - i)
    run_batch(order[i : i + take], token_budget)
    i += take
    done += take
    if done // 2000 != (done - take) // 2000 or i >= n:
        print(f"Размечено: {done} / {n}", flush=True)
synchronize()
inference_seconds = time.perf_counter() - start

# ---------- Сохранение: только добавляю два столбца ----------
start = time.perf_counter()
annotations = data[["record_id", "text_sha256"]].copy()
annotations["roberta_sentiment"] = pd.NA
annotations["roberta_score"] = float("nan")
annotations.loc[can_annotate, "roberta_sentiment"] = [
    roberta.config.id2label[int(label)] for label in labels
]
annotations.loc[can_annotate, "roberta_score"] = scores
assert annotations.loc[can_annotate, "roberta_sentiment"].isin(
    ["negative", "neutral", "positive"]
).all()
assert annotations.loc[can_annotate, "roberta_score"].between(0, 1).all()
annotations.to_csv(output_path, index=False, encoding="utf-8-sig")
output_sha256 = hashlib.sha256(output_path.read_bytes()).hexdigest()

annotated = data.copy()
annotated["roberta_sentiment"] = annotations["roberta_sentiment"]
annotated["roberta_score"] = annotations["roberta_score"]
assert list(annotated.columns) == list(data.columns) + ["roberta_sentiment", "roberta_score"]
annotated.to_csv(annotated_path, index=False, encoding="utf-8-sig")
annotated_sha256 = hashlib.sha256(annotated_path.read_bytes()).hexdigest()
save_seconds = time.perf_counter() - start
total_seconds = time.perf_counter() - started

rss_samples.append(process.memory_info().rss / 1024**2)
stop.set()
sampler.join()

# Ревизия модели из локального кэша (аналог _commit_hash).
model_revision = getattr(roberta.config, "_commit_hash", None)
snapshot = Path.home() / ".cache/huggingface/hub/models--cardiffnlp--twitter-roberta-base-sentiment-latest"
try:
    model_revision = model_revision or (snapshot / "refs/main").read_text().strip()
except OSError:
    pass

metrics = {
    "model": model_name,
    "model_revision": model_revision,
    "batch_size": batch_size,
    "token_budget": token_budget,
    "max_length": max_length,
    "truncation": True,
    "device": "cuda:0" if use_cuda else "cpu",
    "gpu": torch.cuda.get_device_name(device) if use_cuda else None,
    "dtype": "float16" if use_cuda else "float32",
    "attention": "sdpa" if use_cuda else "eager",
    "input_sha256": input_sha256,
    "output_sha256": output_sha256,
    "annotated_sha256": annotated_sha256,
    "rows": len(data),
    "annotated_rows": int(can_annotate.sum()),
    "tokens_total": total_tokens,
    "tokens_per_second": total_tokens / (tokenize_seconds + inference_seconds),
    "texts_per_second": len(texts) / (tokenize_seconds + inference_seconds),
    "read_seconds": read_seconds,
    "model_seconds": model_seconds,
    "tokenize_seconds": tokenize_seconds,
    "annotate_seconds": tokenize_seconds + inference_seconds,
    "inference_seconds": inference_seconds,
    "save_seconds": save_seconds,
    "total_seconds": total_seconds,
    "rss_start_mib": rss_samples[0],
    "rss_peak_sampled_mib": max(rss_samples),
    "rss_sample_interval_seconds": 0.1,
    "peak_gpu_allocated_mib": torch.cuda.max_memory_allocated(device) / 1024**2 if use_cuda else None,
    "python": platform.python_version(),
    "pandas": pd.__version__,
    "torch": str(torch.__version__),
    "transformers": transformers.__version__,
    "os": platform.platform(),
    "processor": platform.processor(),
    "logical_cpus": os.cpu_count(),
    "ram_mib": psutil.virtual_memory().total / 1024**2,
    "cuda_version": torch.version.cuda,
}
with metrics_path.open("w", encoding="utf-8") as f:
    json.dump(metrics, f, ensure_ascii=False, indent=2)

print(annotations["roberta_sentiment"].value_counts(dropna=False))
print(f"Время инференса: {inference_seconds:.3f} сек.")
print(f"Время разметки (токенизация + инференс): {tokenize_seconds + inference_seconds:.3f} сек.")
print(f"Полное время: {total_seconds:.3f} сек.")
print("Сохранено:", output_path.name, annotated_path.name, metrics_path.name)
