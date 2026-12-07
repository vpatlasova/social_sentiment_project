# Замер исходного варианта (pipeline, fp32, padding до 512) на небольшой выборке.
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import torch
from transformers import pipeline

folder = Path(__file__).resolve().parent
model_name = "cardiffnlp/twitter-roberta-base-sentiment-latest"
N = 256

data = pd.read_csv(folder / "unified_before_roberta.csv", dtype=str, keep_default_na=False)
texts = data.loc[data["can_annotate"].str.lower().eq("true"), "text_clean"].tolist()
rng = np.random.default_rng(42)
sample = [texts[i] for i in rng.choice(len(texts), size=N, replace=False)]

analyzer = pipeline("text-classification", model=model_name, device=0)
analyzer(sample[:16], batch_size=16, truncation=True, max_length=512)  # прогрев
torch.cuda.synchronize()

t0 = time.perf_counter()
for i in range(0, len(sample), 16):
    analyzer(sample[i:i + 16], batch_size=16, truncation=True, max_length=512)
torch.cuda.synchronize()
seconds = time.perf_counter() - t0
result = {
    "sample": N,
    "seconds": seconds,
    "texts_per_second": N / seconds,
    "peak_mib": torch.cuda.max_memory_allocated() / 1024**2,
    "estimated_full_seconds": seconds / N * 48120,
}
(folder / "roberta_baseline.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
print(json.dumps(result, ensure_ascii=False, indent=2))
