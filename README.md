<p align="center"><b>This fork carries <a href="https://github.com/jesdga95/basalt/pull/2452">PR&nbsp;#2452</a> and <a href="https://github.com/jesdga95/basalt/pull/2453">PR&nbsp;#2453</a>: the <code>llama</code> architecture (plain-Llama / Llama-3 families) for Basalt, plus the <a href="https://github.com/jesdga95/basalt/pull/2478">benchmark rows</a> its packs measured</b></p>

<p align="center">
  <a href="https://github.com/jesdga95/basalt/pull/2452"><img alt="PR 2452: llama architecture" src="https://img.shields.io/badge/PR_2452-llama_architecture-2f855a?style=flat-square"></a>
  <a href="https://github.com/jesdga95/basalt/pull/2453"><img alt="PR 2453: pack-aware chat dialect" src="https://img.shields.io/badge/PR_2453-pack_aware_dialect-2f855a?style=flat-square"></a>
  <a href="https://github.com/jesdga95/basalt/pull/2478"><img alt="PR 2478: community runs, waiting for #2452" src="https://img.shields.io/badge/PR_2478-community_runs__awaiting_2452-bf8700?style=flat-square"></a>
  <img alt="measured on RTX 5090" src="https://img.shields.io/badge/measured-RTX_5090-2f4a74?style=flat-square">
</p>

- **What did not exist before this work**: `llama` was not an architecture in Basalt — a Llama-2/3/3.1/3.2 checkpoint
  would not convert, would not load, would not answer. Every pack and every benchmark row on this page exists because
  that gap was closed here.
- **What**: `llama` engine support end to end — 128-wide-head kernels, Metaspace + `llama3` tokenizers,
  the checkpoint converter (compressed-tensors NVFP4, fp16/bf16 → `Q8_0`), the `llama`/`llama3` chat
  dialects, the tool-call grammar and parser, the quality suite and the docs pages.
- **Packs built with it and measured** (NVFP4 is the primary pack — 61% of the bytes, twice the decode rate):
  <a href="https://huggingface.co/SeniorGrandMaster/Llama-3.1-8B-Lexi-Uncensored-V2-Heretic-NVFP4-Basalt">Llama-3.1-8B Lexi Uncensored V2 (Heretic) **NVFP4**</a>
  — 5.15 GiB, mean KLD **0.0315 ± 0.0007**, top-1 **95.13 ± 0.11%**, PPL ratio **1.0345 ± 0.0010**, refusals **2/100**
  ·
  <a href="https://huggingface.co/SeniorGrandMaster/Llama-3.1-8B-Lexi-Uncensored-V2-Heretic-Q8_0-Basalt">the same checkpoint at Q8_0</a>
  (fidelity reference: KLD **0.0044**, top-1 **98.35%**) ·
  <a href="https://huggingface.co/SeniorGrandMaster/Nanbeige4.3-33B-Heretic-NVFP4-Basalt">Nanbeige4.3-33B (Heretic) NVFP4</a>
  — all suites over 410 conversations, 192,402 rows, conversation bootstrap.
- **Community benchmark rows** ([PR #2478](https://github.com/jesdga95/basalt/pull/2478), `community-1`, RTX 5090):
  Llama-3.1-8B NVFP4 **269 t/s** decode / **30.6k t/s** prefill 16K, the same pack at Q8_0 134 / 14.1k,
  Nanbeige4.3-33B NVFP4 **72 t/s** decode / 9.0k prefill 16K — all with `--kv int8`.
  The row gate closes any row whose model name is not yet in `tools/check_benchmarks.py`, so #2478 was closed and the
  three run files wait on this branch: they reopen as soon as the `llama` names land with #2452.
- **How they were quantized and measured**: [`tools/recipes/`](https://github.com/Selim-KESGIN/basalt/tree/tools-recipes/tools/recipes)
  (branch `tools-recipes`) — the NVFP4 quantization recipe, the 100-prompt refusal probe, the `llama3` bench-fixture
  generator and the pack section-table reader, plus the two traps they encode (`llmcompressor` matches module class
  names, so lowercase `"linear"` silently quantizes nothing; and `--kv nvfp4`/`k8v5` need 256-wide heads, which this
  family does not have).
- **Branches**: `pr1-llama` (architecture, 13 commits) → `pr2-llama3-tools` (stacked: pack-aware vocabulary, 14),
  `pr3-community` (the three run files).

---

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/basalt-lockup-dark.png"><img src="assets/basalt-lockup-light.png" alt="Basalt" width="480"></picture></p>

Basalt is a local inference engine for large language models: **Qwen3.8-Flash-Next**, **DeepSeek-V4.1-Flash**, **Qwen3.8-27B**, **Qwen4-35B-A3B**, **Qwen3.6-35B-A3B**, **Hy4-flash**, **Inkling 2 Mini**, **ERNIE-5.5-Flash**, **Gemma 4** and **GLM-5.3-Flash**. It runs
on an NVIDIA Blackwell GPU (sm_120) on Linux and Windows x64, and on the integrated Blackwell of the DGX Spark and the RTX Spark
(Arm64, sm_121), with what does not fit in VRAM
(the experts of a mixture-of-experts model) in system RAM, and optionally on more GPUs. The server speaks the OpenAI and Anthropic APIs. Website: [basaltllm.com](https://basaltllm.com).

<p align="center"><img src="docs/img/frontend.gif" alt="The Basalt web UI while a reply streams" width="720"></p>

**Help wanted:** spare Blackwell compute for testing? See [Contributing](CONTRIBUTING.md#other-ways-to-help).

Questions, help or just hanging out: join the [Discord](https://discord.gg/HMakYWw9G6).

<p align="center">
  <a href="https://github.com/sponsors/jesdga95"><img src="assets/donate/github.svg" height="44" alt="Sponsor on GitHub"></a>
  <a href="https://ko-fi.com/jesdga"><img src="assets/donate/kofi.svg" height="44" alt="Support on Ko-fi"></a>
  <a href="https://paypal.me/jesdga"><img src="assets/donate/paypal.svg" height="44" alt="Donate on PayPal"></a>
</p>

## Requirements

- Linux x86-64 with AVX2, or Windows 10 1903+ x64, with an NVIDIA Blackwell GPU (compute capability 12.0) ([platforms](docs/platforms.md)).
- Or a DGX Spark or another GB10 machine: Linux Arm64 with its integrated Blackwell GPU (12.1) ([Arm64](docs/arm64.md)).
- Or an RTX Spark laptop: Windows on Arm with the N1X's integrated Blackwell GPU (12.1) and CUDA 13.4+ ([Arm64](docs/arm64.md#windows-on-arm)).
- An NVIDIA driver of the R580 branch or newer, and the CUDA 13 toolkit (or its cuBLAS package): Basalt loads cuBLAS at run time.
- To build: CMake 3.30+ with Ninja and GCC 13+ on Linux, or Visual Studio 2022+ with its C++ workload on Windows.
- Enough system RAM for the experts that do not fit in VRAM.
- The prebuilt Linux archives need glibc 2.38 and a libstdc++ with `GLIBCXX_3.4.32` (GCC 13's), so they do not run on Ubuntu 22.04 (glibc 2.35). Build from source or use the container image there ([platforms](docs/platforms.md#release-archives)).

## Quick start

Either unpack a prebuilt archive (Linux and Windows, x64 and Arm64) from a
[release](https://github.com/jesdga95/basalt/releases) and make the server's Python environment in its folder with
[uv](https://docs.astral.sh/uv/getting-started/installation/):

```sh
cd basalt-vX.Y.Z-linux-x64
uv sync                                 # .venv with the packages uv.lock pins, and a Python 3.12+ if the machine has none
```

Or build from source, which also makes `.venv` (and fetches uv when it is not installed):

```sh
git clone https://github.com/jesdga95/basalt && cd basalt
cmake --workflow --preset release       # every model: bin/basalt, bin/basalt-bench, bin/basalt-vision, and .venv
```

Optional, to build only some models:

```sh
cmake --preset release -DBASALT_MODELS=qwen4exp && cmake --build --preset release
```

The preset builds with Ninja on Linux and with Visual Studio on Windows, so no Developer prompt is needed. A build of
some models only, the tests, or a generator of your own: [building](docs/building.md).

Then check the machine. `basalt doctor` names each missing piece (driver, GPU, cuBLAS, Python packages) in one line with
its fix, and `basalt serve` runs the same checks before it starts:

```sh
bin/basalt doctor
```

This example uses one Blackwell card. From the Basalt folder, download the [Qwen4 NVFP4 pack](docs/models/qwen4-35b-a3b.md):

```sh
hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir models
```

Put the settings in `basalt_config.json`:

```json
{
  "version": 2,
  "models": [{ "model": "models/Qwen4-35B-A3B-NVFP4.basalt", "alias": "qwen4", "gpu": 0, "kv": "int8", "max-context": 8192 }],
  "server": { "port": 8080 }
}
```

```sh
bin/basalt serve --config basalt_config.json
```

On Windows, start it with `.\bin\basalt.exe serve --config basalt_config.json`. The console logs `loaded` when the weights are ready. A client can check the `loaded` field at `http://127.0.0.1:8080/health`.

Send the first message with the OpenAI-compatible API:

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32,"reasoning_effort":"none"}'
```

In PowerShell:

```powershell
$body = '{"model":"qwen4","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32,"reasoning_effort":"none"}'
(Invoke-RestMethod -Uri 'http://127.0.0.1:8080/v1/chat/completions' -Method Post -ContentType 'application/json' -Body $body).choices[0].message.content
```

See [configuration](docs/configuration/index.md) and [example configurations](docs/configuration/examples.md) for other context sizes and multi-GPU setups.

## Models

| Model | Context | Drafter | Images | Pack | Precision |
|---|---|---|---|---|---|
| [Qwen3.8-Flash-Next](docs/models/qwen38-flash-next.md) | 262K, longer with YaRN | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) | [precision](docs/precision/qwen38-flash-next.md) |
| [DeepSeek-V4.1-Flash](docs/models/deepseek41.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt) ([STQ](docs/models/deepseek41.md#community-stq-packs)) | [precision](docs/precision/deepseek41.md) |
| [Qwen3.8-27B](docs/models/qwen38-27b.md) | 262K | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt) | [precision](docs/precision/qwen38-27b.md) |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | 1M | DFlash 2, MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) ([STQ](docs/models/qwen4-35b-a3b.md#community-stq-packs)) | [precision](docs/precision/qwen4-35b-a3b.md) |
| [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md) | 262K | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt) | [precision](docs/precision/qwen36-35b-a3b.md) |
| [Hy4-flash](docs/models/hy4-flash.md) | 1M | DFly2 | yes | [Hugging Face](https://huggingface.co/jesdga/Hy4-flash-Basalt) ([hybrids](docs/models/hy4-flash.md#community-hybrid-packs)) | [precision](docs/precision/hy4-flash.md) |
| [Inkling 2 Mini](docs/models/inkling2.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt) | [precision](docs/precision/inkling2.md) |
| [ERNIE-5.5-Flash](docs/models/ernie55.md) | 1M | DSpark | no | [Hugging Face](https://huggingface.co/florian862-art/ERNIE-5.5-Flash-Preview-Basalt) | [precision](docs/precision/ernie55.md) |
| [Gemma 4](docs/models/gemma4.md) | 262K | assistant drafter | 26B A4B and 31B | [Hugging Face](https://huggingface.co/jesdga/Gemma-4-Basalt) | [precision](docs/precision/gemma4.md) |
| [GLM-5.3-Flash](docs/models/glm-5-3-flash.md) | the pack's own | next-n, off by default | no | [convert from Unsloth's GGUFs](docs/models/glm-5-3-flash.md#pack) | [precision](docs/models/glm-5-3-flash.md#against-the-bf16-reference) |

Every model reads documents (PDF, text), and its drafter is on by default unless the table says otherwise.

STQ-Trellis (`v8`) packs use mixed-bitrate per-expert trellis quantization (1.50 to 4.00 bpw) for smaller VRAM/RAM footprints; supported for DeepSeek-V4.1-Flash (single GPU, two-GPU `--gpu-mode split`, and multi-GPU `--gpu-mode peer`, with lower KLD at matched size) and Qwen4-35B-A3B (single GPU), with further models to follow.

All models compared, with each one's context limit, flags and cards: [models](docs/models/index.md).

## Video

Qwen4-35B-A3B, Qwen3.8-Flash-Next and Qwen3.8-27B read video; DeepSeek, Hy4-flash, Inkling 2 Mini, ERNIE-5.5-Flash, Gemma 4 and GLM-5.3-Flash do not. A video is named like an image in a chat message, and needs
`--vision` and FFmpeg on the machine. Flash-Next decodes frames on the GPU with NVDEC; the 27B decodes them on the CPU.
How a request names a video, and the limits: [video](docs/running.md#video).

## Documentation

- **About:** [what Basalt is and who makes it](docs/about.md).
- **Run:** [running](docs/running.md), [configuration](docs/configuration/index.md), [models and the router](docs/configuration/models.md),
  [sampling](docs/configuration/sampling.md), [image sources](docs/configuration/image-sources.md),
  [documents](docs/configuration/documents.md),
  [diagnostics](docs/configuration/diagnostics.md), [platforms](docs/platforms.md).
- **Models:** [models](docs/models/index.md), [Flash-Next](docs/models/qwen38-flash-next.md), [DeepSeek](docs/models/deepseek41.md),
  [Qwen3.8-27B](docs/models/qwen38-27b.md), [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md), [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md), [Hy4-flash](docs/models/hy4-flash.md), [Inkling 2 Mini](docs/models/inkling2.md),
  [ERNIE-5.5-Flash](docs/models/ernie55.md), [Gemma 4](docs/models/gemma4.md),
  [the `.basalt` file](docs/model-file.md), [file format changes](docs/basalt-file-changelog.md).
- **Quality:** [precision](docs/precision/index.md), [method](docs/precision/quality-suite.md).
- **Build and develop:** [building](docs/building.md), [adding a model](docs/architecture/adding-a-model.md), [community runs](docs/community.md),
  [changelog](docs/changelog/index.md), [contributing](CONTRIBUTING.md).

## Credits

- **Code:** [Strata](https://github.com/Niko1221/Strata), the project Basalt forks (MIT); [Infernix](https://github.com/Wallawalla47/Infernix)
  (Ian Ranson and contributors, Apache-2.0), whose kernels are adapted; [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp)
  (MIT); and [NInfer](https://github.com/Neroued/ninfer) (Neroued and contributors, Apache-2.0), whose FP8, int8 and expert
  kernels are adapted. Licences: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
- **Models:** [Qwen](https://huggingface.co/Qwen), [DeepSeek](https://huggingface.co/deepseek-ai), [Tencent](https://huggingface.co/tencent) (Hy4-flash), Thinking Machines Lab (Inkling 2 Mini), [Baidu](https://huggingface.co/baidu) (ERNIE-5.5-Flash) and [Google](https://huggingface.co/google) (Gemma 4), under the licences on their cards;
  [Unsloth](https://huggingface.co/unsloth)'s GGUFs; [NVIDIA](https://huggingface.co/nvidia)'s NVFP4 checkpoints;
  [QUASAR-QAT](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4)'s NVFP4 27B (Apache-2.0); [z-lab](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)'s DFlash 2 drafter.

Thank you to everyone who has [contributed](https://github.com/jesdga95/basalt/graphs/contributors) or
[sponsored](https://github.com/sponsors/jesdga95) the project.

## License

MIT, see [LICENSE](LICENSE).
