"""Make tiktoken's GPT-2 tokenizer work offline.

``tiktoken.get_encoding("gpt2")`` downloads ``vocab.bpe`` and ``encoder.json``
from OpenAI on first use and caches them in ``$TIKTOKEN_CACHE_DIR`` (file name
= sha1 of the URL, contents checked against a fixed sha256). Those same two
files ship with the GPT-2 weights in ``models/gpt2/<size>/``, so we copy them
into the cache under the names tiktoken expects. After that, every
``tiktoken.get_encoding("gpt2")`` call works without network access.
"""

import hashlib
import os
import tempfile
import warnings
from pathlib import Path

DEFAULT_MODELS_DIR = Path(__file__).resolve().parent.parent / "models" / "gpt2"

# URL tiktoken requests -> (local file name, expected sha256).
# Values from tiktoken_ext/openai_public.py::gpt2
_GPT2_FILES = {
    "https://openaipublic.blob.core.windows.net/gpt-2/encodings/main/vocab.bpe": (
        "vocab.bpe",
        "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5",
    ),
    "https://openaipublic.blob.core.windows.net/gpt-2/encodings/main/encoder.json": (
        "encoder.json",
        "196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783",
    ),
}


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def setup_offline_tiktoken(models_dir=None, cache_dir=None):
    """Seed tiktoken's cache with GPT-2 tokenizer files from ``models_dir``.

    Call this before ``tiktoken.get_encoding("gpt2")``. Safe to call repeatedly.
    Returns the cache directory in use.
    """
    models_dir = Path(models_dir) if models_dir else DEFAULT_MODELS_DIR
    cache_dir = (cache_dir
                 or os.environ.get("TIKTOKEN_CACHE_DIR")
                 or os.path.expanduser("~/.cache/tiktoken"))
    os.environ["TIKTOKEN_CACHE_DIR"] = cache_dir
    os.makedirs(cache_dir, exist_ok=True)

    for url, (filename, expected_hash) in _GPT2_FILES.items():
        dest = Path(cache_dir) / hashlib.sha1(url.encode()).hexdigest()
        if dest.exists() and _sha256(dest) == expected_hash:
            continue

        sources = [p for p in sorted(models_dir.glob(f"*/{filename}"))
                   if _sha256(p) == expected_hash]
        if not sources:
            warnings.warn(
                f"No valid GPT-2 '{filename}' found in {models_dir}/*/ - "
                f"tiktoken will try to download it from {url}."
            )
            continue

        fd, tmp = tempfile.mkstemp(dir=cache_dir, suffix=".tmp")
        with os.fdopen(fd, "wb") as f:
            f.write(sources[0].read_bytes())
        os.replace(tmp, dest)

    return cache_dir
