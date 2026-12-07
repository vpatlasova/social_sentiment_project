# Проверка качества fp16 против fp32 и замер скорости на выборке.
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers
from transformers import AutoModelForSequenceClassification, AutoTokenizer

folder = Path(__file__).resolve().parent
model_name = "cardiffnlp/twitter-roberta-base-sentiment-latest"
SAMPLE = 2000
MAX_LEN = 512

torch.manual_seed(0)
np.random.seed(0)

data = pd.read_csv(folder / "unified_before_roberta.csv", dtype=str, keep_default_na=False)
texts = data.loc[data["can_annotate"].str.lower().eq("true"), "text_clean"].tolist()
rng = np.random.default_rng(42)
sample_idx = rng.choice(len(texts), size=min(SAMPLE, len(texts)), replace=False)
sample = [texts[i] for i in sample_idx]

try:
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True, use_fast=True)
except Exception:
    tokenizer = None
if tokenizer is None or not getattr(tokenizer, "is_fast", False):
    from transformers import RobertaTokenizerFast
    snapshot = sorted(
        (Path.home() / ".cache/huggingface/hub/models--cardiffnlp--twitter-roberta-base-sentiment-latest/snapshots").glob("*")
    )[-1]
    tokenizer = RobertaTokenizerFast.from_pretrained(str(snapshot), local_files_only=True)
tokenizer.pad_token_id = 1
enc = tokenizer(sample, truncation=True, max_length=MAX_LEN, padding=False,
                return_attention_mask=False, return_token_type_ids=False)
ids_list = enc["input_ids"]
lengths = np.fromiter((len(x) for x in ids_list), dtype=np.int32, count=len(ids_list))
print(f"sample={len(sample)} tokens={lengths.sum()} mean={lengths.mean():.1f}", flush=True)

pad_id = tokenizer.pad_token_id or 1
order = np.argsort(-lengths, kind="stable")


def infer(dtype, budget, batch_cap=64):
    if dtype == "fp16":
        if int(transformers.__version__.split(".")[0]) >= 5:
            kwargs = {"dtype": torch.float16}
        else:
            kwargs = {"torch_dtype": torch.float16}
    else:
        kwargs = {}
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, local_files_only=True,
        attn_implementation="sdpa" if dtype == "fp16" else "eager", **kwargs
    ).to("cuda").eval()
    labels = np.empty(len(sample), dtype=np.int8)
    scores = np.empty(len(sample), dtype=np.float32)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    i = 0
    n = len(order)
    while i < n:
        longest = int(lengths[order[i]])
        take = min(batch_cap, max(1, budget // max(longest, 1)), n - i)
        idx = order[i:i + take]
        seqs = [ids_list[j] for j in idx]
        width = max(len(s) for s in seqs)
        ids = np.full((len(seqs), width), pad_id, dtype=np.int64)
        mask = np.zeros((len(seqs), width), dtype=np.int64)
        for r, s in enumerate(seqs):
            ids[r, :len(s)] = s
            mask[r, :len(s)] = 1
        with torch.inference_mode():
            logits = model(
                input_ids=torch.from_numpy(ids).to("cuda"),
                attention_mask=torch.from_numpy(mask).to("cuda"),
            ).logits
            probs = logits.float().softmax(-1)
            sc, lb = probs.max(-1)
        labels[idx] = lb.cpu().numpy()
        scores[idx] = sc.cpu().numpy()
        i += take
    torch.cuda.synchronize()
    seconds = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated() / 1024**2
    del model
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    return labels, scores, seconds, peak


t0 = time.perf_counter()
lab32, sc32, sec32, peak32 = infer("fp32", 8192, 16)
print(f"fp32: {sec32:.2f}s peak={peak32:.0f}MiB", flush=True)

lab16, sc16, sec16, peak16 = infer("fp16", 16384, 64)
print(f"fp16: {sec16:.2f}s peak={peak16:.0f}MiB", flush=True)

agree = float((lab32 == lab16).mean())
diff = np.abs(sc32 - sc16)
print(f"label agreement={agree:.6f} score MAE={diff.mean():.6f} max={diff.max():.6f}", flush=True)

bench = {}
for budget in (8192, 12288, 16384):
    try:
        lab, sc, sec, peak = infer("fp16", budget, 64)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        bench[budget] = {"error": "oom"}
        print(f"budget={budget}: OOM", flush=True)
        continue
    bench[budget] = {"seconds": sec, "texts_per_second": len(sample) / sec,
                     "peak_mib": peak, "agreement_vs_fp32": float((lab32 == lab).mean())}
    print(f"budget={budget}: {sec:.2f}s {len(sample)/sec:.0f} texts/s peak={peak:.0f}MiB", flush=True)

quality = {
    "model": model_name,
    "sample": len(sample),
    "tokens": int(lengths.sum()),
    "fp32_seconds": sec32,
    "fp16_seconds": sec16,
    "fp16_peak_mib": peak16,
    "fp32_peak_mib": peak32,
    "label_agreement": agree,
    "score_mae": float(diff.mean()),
    "score_max_abs_diff": float(diff.max()),
    "speedup": sec32 / sec16,
    "bench": {str(k): v for k, v in bench.items()},
}
(folder / "roberta_quality.json").write_text(json.dumps(quality, ensure_ascii=False, indent=2))
print("saved roberta_quality.json")
