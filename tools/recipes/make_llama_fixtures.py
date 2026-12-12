#!/usr/bin/env python3
"""llama bench fixture'lerini uretir: root (qwen4exp ChatML) fixture'lerinin ayni
icerigi llama3 sarimina (start_header_id/end_header_id + eot) yeniden dograr.

Kullanim: /home/gm/_python_nvfp4_venv/bin/python tmp/make_llama_fixtures.py
Girdiler: data/bench/*.ids (root, qwen4exp sozlesmesi tmp/tok_qwen/vocab.json ile cozulur)
Ciktilar: data/bench/llama/{conv,struct,prose,prefill}.ids  (ChiKoi7 HF tokenizer'i ile)
"""

from __future__ import annotations

import json
import pathlib
import re
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent
BENCH = REPO / "data" / "bench"
VOCAB = REPO / "tmp" / "tok_qwen" / "vocab.json"
LLAMA_TOK = pathlib.Path(
    "/mnt/twinmos-data/ai_models/Llama-3.1-8B-Lexi-Uncensored-V2-Heretic-ChiKoi7"
)
OUT = BENCH / "llama"

MARK = re.compile(r"<\|im_start\|>(\w+)\n(.*?)<\|im_end\|>", re.S)
_INV: dict[int, str] | None = None


def inv() -> dict[int, str]:
    global _INV
    if _INV is None:
        vocab = json.load(open(VOCAB, encoding="utf-8"))
        _INV = {i: t for t, i in vocab.items()}
    return _INV


def render(toks: list[str]) -> str:
    text = "".join(
        t for t in toks if not t.startswith("<|") or t in ("<|im_start|>", "<|im_end|>")
    )
    return (
        text.replace("Ġ", " ")
        .replace("Ċ", "\n")
        .replace("ĥ", "'")
        .replace("Ļ", " ")
        .replace("Ĥ", '"')
    )


def decode_line(line: str) -> str:
    ids = [int(x) for x in line.strip().split(",")]
    return render([inv().get(i, "") for i in ids])


def decode(root: pathlib.Path) -> str:
    return decode_line(root.read_text().strip().replace("\n", ","))


def to_llama3(text: str, tokenizer) -> list[int]:
    turns = [
        t for t in MARK.findall(text) if t[0] != "assistant"
    ]  # thinking yok: assistant turlari atlanir
    if not turns:  # prefill: sohbet degil, duz metin
        return list(tokenizer(text, add_special_tokens=False)["input_ids"])
    prompt = "".join(
        f"<|start_header_id|>{role}<|end_header_id|>\n\n{content.strip()}<|eot_id|>"
        for role, content in turns
    )
    prompt += "<|start_header_id|>assistant<|end_header_id|>\n\n"
    return list(tokenizer(prompt, add_special_tokens=False)["input_ids"])


def main() -> int:
    sys.path.insert(0, str(REPO))
    from transformers import AutoTokenizer  # noqa: E402

    tok = AutoTokenizer.from_pretrained(LLAMA_TOK)
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ("conv", "struct", "prose", "prefill"):
        root = BENCH / f"{name}.ids"
        if name == "prefill":  # her satir ayri bir prompt: satir satir cevir
            out_lines = []
            for line in root.read_text().splitlines():
                if not line.strip():
                    continue
                ids = to_llama3(decode_line(line), tok)
                out_lines.append(",".join(str(i) for i in ids))
            (OUT / f"{name}.ids").write_text("\n".join(out_lines) + "\n")
            print(
                f"{name}: {len(out_lines)} satir -> data/bench/llama/prefill.ids",
                flush=True,
            )
            continue
        text = decode(root)
        turns = [t for t in MARK.findall(text) if t[0] != "assistant"]
        ids = to_llama3(text, tok)
        (OUT / f"{name}.ids").write_text(",".join(str(i) for i in ids) + "\n")
        print(
            f"{name}: {len(ids)} token, {len(turns)} tur -> data/bench/llama/{name}.ids",
            flush=True,
        )
        print(f"   kuyruk: {tok.decode(ids[-10:])!r}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
