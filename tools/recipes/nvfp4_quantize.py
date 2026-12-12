#!/usr/bin/env python3
"""A2: Llama-3.1-8B Lexi Heretic (fp16) -> NVFP4 (compressed-tensors) nicellemesi.

llmcompressor 0.15 + compressed-tensors: scheme "NVFP4" (E2M1 ağırlık + 1x16 blok
ölçekleri + tensor geneli global ölçek). Çıktı, basalt dönüştürücüsünün Nanbeige'den
tanıdığı format: weight_packed / weight_scale / weight_global_scale. lm_head ve
giriş gömmesi BF16 kalır (dönüştürücü --head varsayılanıyla FP8 satırlara yuvarlar).

GPU ister (kalibrasyon ileri geçirimi). Kullanım (fn DURDUYKEN):
  /home/gm/_python_nvfp4_venv/bin/python /home/gm/_basalt_work/tmp/nvfp4_quantize.py
"""

from __future__ import annotations

import os
import time

SRC = "/mnt/twinmos-data/ai_models/Llama-3.1-8B-Lexi-Uncensored-V2-Heretic-ChiKoi7"
OUT = "/mnt/twinmos-data/ai_models/Llama-3.1-8B-Lexi-Uncensored-V2-Heretic-NVFP4-ct"
DATASET = "NeelNanda/pile-10k"
N_SAMPLES = 256
MAX_LEN = 2048


def main() -> int:
    t0 = time.time()
    os.environ.setdefault("HF_HOME", "/mnt/twinmos-data/ai_models/.hf_cache")
    import torch
    from datasets import load_dataset
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import QuantizationModifier
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[{time.time()-t0:6.1f}s] model yükleniyor: {SRC}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(SRC, torch_dtype=torch.float16)
    tok = AutoTokenizer.from_pretrained(SRC)
    print(f"[{time.time()-t0:6.1f}s] kalibrasyon verisi: {DATASET}", flush=True)
    ds = load_dataset(DATASET, split="train").select(range(N_SAMPLES))
    ds = ds.map(
        lambda x: tok(x["text"], truncation=True, max_length=MAX_LEN),
        batched=True,
        remove_columns=ds.column_names,
    )
    print(
        f"[{time.time()-t0:6.1f}s] oneshot NVFP4 başlıyor ({N_SAMPLES} örnek)",
        flush=True,
    )
    # llmcompressor 0.15 targets module class names; the default (["Linear"]) is right —
    # passing lowercase "linear" matches nothing and silently saves the model unchanged.
    oneshot(
        model=model,
        dataset=ds,
        recipe=QuantizationModifier(scheme="NVFP4", ignore=["lm_head"]),
    )
    print(f"[{time.time()-t0:6.1f}s] kaydediliyor: {OUT}", flush=True)
    model.save_pretrained(OUT, save_compressed=True)
    tok.save_pretrained(OUT)
    print(
        f"[{time.time()-t0:6.1f}s] TAMAM — dönüştürme: convert.py --checkpoint {OUT}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
