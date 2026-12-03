# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A learning project that implements a GPT-style LLM from scratch, following Sebastian Raschka's *Build a Large Language Model From Scratch*, targeting Intel hardware. Work happens in one notebook per chapter (`ch02_text_data.ipynb`, `ch03_attention.ipynb`, `ch04_gpt_model.ipynb`, `ch05_pretraining.ipynb`, `ch06_classification_finetuning.ipynb`), each runnable on its own. `llm_from_scratch.ipynb` is the original all-in-one notebook they were split from.

Each chapter notebook starts with a **Setup** cell that imports what it needs from earlier chapters via the `llm/` package (`llm/ch02.py` … `llm/ch05.py`), which holds copies of the *final* versions of reusable code (dataloader, `MultiHeadAttention`, `GPTModel` + parts, training/generation/weight-loading helpers). Concepts are still built step by step inside the notebooks; the modules are the "finished" copies. When a chapter is complete and a later chapter needs its code, copy the final versions into a new `llm/chXX.py`. If notebook code that's also in `llm/` changes, update the module too. Notebooks live in the repo root so relative paths (`the-verdict.txt`, `models/`, `train.csv`, `gpt_download.py`) work.

## Environment & commands

Dependencies are managed with `uv` (`pyproject.toml`, `uv.lock`, Python pinned to 3.10 in `.python-version`).

- `uv sync` — install declared dependencies into `.venv`
- `uv run jupyter lab` (or `jupyter notebook`) — launch the notebook
- `uv run jupyter nbconvert --to notebook --execute --inplace ch05_pretraining.ipynb` — run one chapter notebook end-to-end

There is no test suite, linter, or build step.

**Offline use:** `tiktoken.get_encoding("gpt2")` normally downloads its vocab files. Notebooks call `llm.tokenizer.setup_offline_tiktoken()` in their setup first, which seeds tiktoken's cache from `models/gpt2/*/vocab.bpe` + `encoder.json` (gitignored; synced with the weights). Any new notebook using the GPT-2 tokenizer should do the same.

**Important dependency gap:** the notebook imports `torch`, `tiktoken`, and `matplotlib`, but `pyproject.toml` only declares `jupyter`. These ML libraries are not in `uv.lock` and must be installed separately (e.g. `uv pip install torch tiktoken matplotlib`). When adding code that needs a new library, expect to install it manually rather than assuming `uv sync` provides it.

## Notebook structure

The notebooks build the model incrementally, mirroring the book's chapters:

- **Ch. 2 — Working with text data**: regex tokenizer (`basic_tokenizer`), `SimpleTokenizerV1`/`V2` (vocab + `<|unk|>`/`<|endoftext|>` special tokens), byte-pair encoding via `tiktoken`, then `GPTDatasetV1` + `create_dataloader_v1` for sliding-window input/target pairs.
- **Ch. 3 — Attention**: progression of `SelfAttention_v1` → `SelfAttention_v2` (uses `nn.Linear`) → `CausalAttention` (masking + dropout) → `MultiHeadAttentionWrapper` (stacked heads) → `MultiHeadAttention` (single matrix with weight splits). Each class is a refinement of the previous — preserve this teaching progression rather than collapsing them.
- **Ch. 4 — GPT model**: `DummyGPTModel`/`DummyTransformerBlock`/`DummyLayerNorm` placeholders, then real `LayerNorm`, `GELU`, `FeedForward`, `TransformerBlock`, `GPTModel`, and `generate_text_simple`.
- **Ch. 5 — Pretraining**: loss/perplexity, train/val loaders, `train_model_simple`, decoding strategies (temperature, top-k, `generate`), saving/loading `models/model.pth`, and loading OpenAI GPT-2 weights (`gpt_download.py`, `load_weights_into_gpt`, cached in `models/gpt2/`).
- **Ch. 6 — Classification fine-tuning** (in progress): SMS spam dataset, `SpamDataset`, loading pretrained GPT-2 and replacing the output head.

`the-verdict.txt` (Edith Wharton, "The Verdict") is the text corpus used throughout for tokenization and dataloader examples.

## Conventions

- Versioned class names (`...V1`, `...V2`, `_v1`, `_v2`) are intentional — they show successive implementations of the same concept. Don't rename or merge them.
- Code targets Intel hardware; when adding device/accelerator code, prefer Intel paths (`torch.xpu`, but `torch.cuda` should also be an option as sometimes use Colab) and write device-agnostic checks rather than hardcoding CUDA.
- when creating quizzes, focus on concepts learned rather than just the code that is present in the notebook. Some pytorch questions can and should be asked, but only for the important elements. 
