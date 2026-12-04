"""Prompt rendering and reply parsing for non-gpt-oss arms (GLM-5.3-Flash, Nemotron-3-Super).

gpt-oss arms keep using ``harmony.py``. The other families use tinker-cookbook renderers, as in Anish's
grader-knowledge runs (``glm5_3_high_reasoning`` / ``nemotron3``; prices from his ``gklib.py``). The cookbook
hard-depends on torch, which must not be installed locally, so its wheel is unpacked without dependencies into
``~/.cache/rsrl/`` and torch is stubbed (rendering never uses it). Same approach as ``ci_repo/chat.py``.
Needs ``--with transformers --with pillow --with pydantic`` on the uv command line.
"""

from __future__ import annotations

import subprocess
import sys
import types
from pathlib import Path

from harmony import ParsedResponse

COOKBOOK = "tinker-cookbook==0.7.1"
COOKBOOK_DIR = Path.home() / ".cache" / "rsrl" / COOKBOOK.replace("==", "-")

# family -> (Tinker base model, HF tokenizer, cookbook renderer, $/token prefill, $/token sample)
FAMILIES = {
    "glmflash": ("zai-org/GLM-5.3-Flash:peft:262144", "zai-org/GLM-5.3-Flash", "glm5_3_high_reasoning",
                 0.84e-6, 2.11e-6),
    "nemo3super": ("nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16:peft:262144",
                   "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16", "nemotron3", 0.6e-6, 1.6e-6),
}


def _cookbook():
    """Import tinker_cookbook.renderers without torch."""
    if not (COOKBOOK_DIR / "tinker_cookbook").exists():
        COOKBOOK_DIR.mkdir(parents=True, exist_ok=True)
        subprocess.run(["uv", "run", "-q", "--no-project", "--with", "pip", "python", "-m", "pip", "download", "-q",
                        "--no-deps", COOKBOOK, "-d", str(COOKBOOK_DIR)], check=True)
        whl = next(COOKBOOK_DIR.glob("tinker_cookbook-*.whl"))
        import zipfile
        zipfile.ZipFile(whl).extractall(COOKBOOK_DIR)
    import transformers  # noqa: F401  (import before the stub: transformers probes for a real torch)
    try:
        import torch  # noqa: F401
    except ImportError:
        stub = types.ModuleType("torch")
        stub.Tensor = type("Tensor", (), {})

        def _unavailable(*a, **k):
            raise RuntimeError("torch is stubbed out (rendering only)")
        stub.tensor = _unavailable
        sys.modules["torch"] = stub
    if str(COOKBOOK_DIR) not in sys.path:
        sys.path.insert(0, str(COOKBOOK_DIR))
    from tinker_cookbook import renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer
    return renderers, get_tokenizer


class Family:
    """Renderer, tokenizer, stop tokens and prices for one non-gpt-oss family."""

    def __init__(self, family: str):
        self.name = family
        self.base_model, hf, rname, self.price_prefill, self.price_sample = FAMILIES[family]
        renderers, get_tokenizer = _cookbook()
        self.tok = get_tokenizer(hf)
        self.renderer = renderers.get_renderer(rname, self.tok)
        self.stops = list(self.renderer.get_stop_sequences())

    def prompt(self, messages: list[dict]):
        return self.renderer.build_generation_prompt([{"role": m["role"], "content": m["content"]} for m in messages])

    def parse(self, tokens: list[int]) -> tuple[ParsedResponse, str]:
        """The generation prompt ends inside <think>, so a reply is "<reasoning></think><answer>". A reply that
        never closes </think> (truncated, or ended after reasoning) has no final answer."""
        raw = self.tok.decode(tokens)
        finished = bool(tokens) and tokens[-1] in self.stops
        text = self.tok.decode(tokens[:-1] if finished else tokens)
        if "</think>" in text:
            analysis, final = text.split("</think>", 1)
        else:
            analysis, final = text, ""
        analysis = analysis.replace("<think>", "").strip()
        return ParsedResponse(analysis=analysis, final=final.strip(), finished=finished, n_messages=1), raw
