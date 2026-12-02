"""LLM inference engine detection.

The GPU list alone never answers the question an operator actually has:
"which engine is holding this VRAM, with which model, and why is it hot".
``nvidia-smi`` gives a bare process name, so the model, quant and context size
are recovered from the command line. Everything here is pure string parsing so
it can be tested without a GPU.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

# Longest alternative first: Python's | picks the first branch that matches,
# so "Q4_K_M" would otherwise be read as "Q4_K".
QUANT_RE = re.compile(
    r"(IQ\d_[A-Z]\d*|Q\d_K_M|Q\d_X_S|Q\d_[KMSkms]|Q\d_\d|"
    r"FP16|fp16|BF16|F16|F32|INT8|int8|GGUF|gguf)"
)

FAMILIES = {
    "strata": ("strata",),
    "llama.cpp": ("llama-server", "llama-server.exe", "llama-bench", "llama-cli"),
    "ollama": ("ollama", "ollama_llama_server"),
    "vllm": ("vllm", "vllm serve", "vllm/worker"),
    "sglang": ("sglang", "sglang.launch_server"),
    "text-gen-webui": ("text_generation_webui", "text-gen-webui", "server.py"),
    "tgi": ("text_generation_launcher", "text-generation-inference"),
    "trt-llm": ("tensorrt_llm", "trtllm", "tritonserver"),
    "comfyui": ("comfyui", "comfy"),
    "mlx": ("mlx_lm", "mlx.server"),
}

MODEL_FLAGS = (
    "--pack", "--model", "--model-path", "--model_id", "--ple-gguf", "--gguf", "-m", "-f",
)
CTX_FLAGS = ("--max-context", "--ctx-size", "--ctx", "-c", "--n_ctx", "--context-length", "--max-model-len")
# Layer counts (--n-gpu-layers) are not device assignments: reading them as a
# split invented GPU bindings that never happened.
SPLIT_FLAGS = ("--tensor-split", "--device", "--devices", "--parallel")


def _flag_value(tokens: List[str], flags) -> Optional[str]:
    """Value of a flag: ``--flag=value`` or the token immediately after it.

    Scanning further than the next token turns an unrelated value into a
    model path, e.g. ``llama-server -m --host 127.0.0.1`` used to report
    ``127.0.0.1`` as the model.
    """
    for i, tok in enumerate(tokens):
        if "=" in tok:
            key, _, val = tok.partition("=")
            if key in flags and val:
                return val
        elif tok in flags:
            if i + 1 < len(tokens) and not tokens[i + 1].startswith("-"):
                return tokens[i + 1]
            return None
    return None


def tokenize(cmdline: str) -> List[str]:
    return [t for t in cmdline.replace("\r", " ").replace("\n", " ").split() if t]


def _name_matches(token: str, name: str) -> bool:
    """Match an executable name against one argv token, not loose substring soup.

    A bare substring is what made ``http.server`` look like a llama.cpp server
    and ``vllm.entrypoints.openai.api_server`` look like llama.cpp too.
    """
    base = os.path.basename(token.replace("\\", "/")).lower()
    return base == name or base.startswith((name + ".", name + "-", name + "_"))


def family_of(cmdline: str) -> Optional[str]:
    toks = tokenize(cmdline)
    low = cmdline.lower()
    best = None
    best_len = 0
    for fam, names in FAMILIES.items():
        for n in names:
            n_low = n.lower()
            hit = any(_name_matches(t, n_low) for t in toks)
            if not hit and " " in n_low and n_low in low:
                hit = True  # multi-word forms such as "vllm serve"
            if hit and len(n_low) > best_len:
                best, best_len = fam, len(n_low)
    return best


@dataclass
class Engine:
    pid: int = 0
    family: str = ""
    model: str = ""
    quant: str = ""
    pack: str = ""
    ctx: str = ""
    split: str = ""
    device_indices: List[str] = field(default_factory=list)
    used_mib: float = 0.0
    cmdline: str = ""

    @property
    def label(self) -> str:
        bits = [self.family or "process"]
        if self.pack:
            bits.append(os.path.basename(self.pack) or self.pack)
        if self.model:
            bits.append(os.path.basename(self.model) or self.model)
        return " ".join(bits)

    @property
    def tags(self) -> str:
        bits = []
        if self.quant:
            bits.append(self.quant.upper())
        if self.ctx:
            bits.append("ctx " + self.ctx)
        if self.split:
            bits.append("split " + self.split)
        return " ".join(bits)


def parse_cmdline(pid: int, cmdline: str, used_mib: float = 0.0) -> Optional[Engine]:
    fam = family_of(cmdline)
    if not fam:
        return None
    toks = tokenize(cmdline)
    model = _flag_value(toks, MODEL_FLAGS) or ""
    ctx = _flag_value(toks, CTX_FLAGS) or ""
    split = _flag_value(toks, SPLIT_FLAGS) or ""
    pack = _flag_value(toks, ("--pack",)) or ""
    quant = ""
    for src in (model, pack, cmdline):
        m = QUANT_RE.search(src or "")
        if m:
            quant = m.group(1)
            break
    return Engine(pid=pid, family=fam, model=model, quant=quant, pack=pack, ctx=ctx, split=split,
                  used_mib=used_mib, cmdline=cmdline)


def group_by_pid(processes, cmdlines: Dict[int, str], index_by_uuid: Dict[str, str]):
    """One engine can own several GPUs: NVML emits one row per (pid, gpu)."""
    by_pid: Dict[int, List] = {}
    for p in processes:
        by_pid.setdefault(p.pid, []).append(p)
    out = []
    for pid, rows in sorted(by_pid.items()):
        used = sum((r.used_mib or 0.0) for r in rows)
        cmd = cmdlines.get(pid, "") or rows[0].cmdline or rows[0].name
        eng = parse_cmdline(pid, cmd, used)
        if not eng:
            continue
        for r in rows:
            idx = index_by_uuid.get(r.uuid)
            if idx is not None and idx not in eng.device_indices:
                eng.device_indices.append(idx)
        out.append(eng)
    return out


__all__ = ["Engine", "parse_cmdline", "group_by_pid", "family_of", "QUANT_RE"]
