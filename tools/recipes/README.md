# recipes — how the llama packs were quantized and measured

Four scripts, the ones that produced the published packs and the numbers quoted in the pull requests.
They are local recipes (absolute paths to this machine's checkpoints), kept here as provenance: the
architecture itself is in the pull requests, this is the "how did you measure it" answer.

| script | what it does | needs |
| --- | --- | --- |
| `nvfp4_quantize.py` | an fp16 checkpoint → NVFP4 (compressed-tensors): `QuantizationModifier(scheme="NVFP4", ignore=["lm_head"])`, calibrated on 256 samples of `NeelNanda/pile-10k` at 2048 tokens | GPU, the `llmcompressor` venv |
| `refusal_test.py` | the 100-prompt self-capability refusal probe against a pack served on port 8087 (greedy, temperature 0) | a served pack |
| `make_llama_fixtures.py` | re-templates the root bench fixtures (ChatML) into the `llama3` dialect and writes `data/bench/llama/*.ids` | a `llama3` tokenizer + the root `vocab.json` |
| `pack_sections.py` | reads a `.basalt` pack's section table (name at `64 + 128*i`, then `u64` offset and `u64` size) | none |

Two traps these scripts encode, both learned the hard way:

- `llmcompressor` 0.15 matches **module class names**: the default `["Linear"]` is correct, and lowercase
  `"linear"` matches nothing — no error, the model is saved unchanged. A "NVFP4" pack that is 9 GB is this bug.
- `--kv nvfp4` and `--kv k8v5` quantize a head as one 256-wide transform, so the `llama` family (128-wide heads)
  takes `fp16` or `int8` only; the engine refuses the others at startup rather than shipping silently wrong KV.
