"""Full command lines for GPU processes.

``nvidia-smi`` only reports ``process_name`` (one token, often useless: three
different GGUF servers all print ``python``). The full command line is where
the model file, quant and context size live, so it is read per-platform:

* POSIX: ``/proc/<pid>/cmdline`` (no subprocess, no dependency)
* Windows: one batched ``Get-Process`` call per frame, not one per pid
"""

from __future__ import annotations

import os
import subprocess
from typing import Dict, Iterable, List

POSIX = os.name == "posix"


def read_cmdline_posix(pid: int) -> str:
    path = "/proc/%d/cmdline" % pid
    try:
        with open(path, "rb") as fh:
            raw = fh.read()
    except OSError:
        return ""
    parts = [p.decode("utf-8", "replace") for p in raw.split(b"\0") if p]
    return " ".join(parts)


def read_cmdlines_windows(pids: Iterable[int], timeout: float = 2.0) -> Dict[int, str]:
    pids = [int(p) for p in pids]
    if not pids:
        return {}
    joined = ",".join(str(p) for p in pids)
    # One call for the whole frame. CommandLine needs permissions for other
    # users' processes, so a missing value degrades to the process name.
    script = "Get-Process -Id %s | For-Each-Object { '{0}`t{1}' -f $_.Id,($_.CommandLine -join ' ') }" % joined
    try:
        p = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return {}
    out: Dict[int, str] = {}
    text = (p.stdout or b"").decode("utf-8", "replace")
    for line in text.splitlines():
        if "\t" not in line:
            continue
        pid_s, cmd = line.split("\t", 1)
        try:
            out[int(pid_s.strip())] = cmd.strip()
        except ValueError:
            continue
    return out


def read_cmdlines(pids: Iterable[int], platform: str | None = None) -> Dict[int, str]:
    """Best-effort pid -> cmdline. Missing entries just fall back to ``name``."""
    pids = list({int(p) for p in pids})
    res: Dict[int, str] = {}
    if platform in (None, "posix") and POSIX:
        for pid in pids:
            cmd = read_cmdline_posix(pid)
            if cmd:
                res[pid] = cmd
    elif platform in (None, "windows") and os.name == "nt":
        res.update(read_cmdlines_windows(pids))
    return res


__all__ = ["read_cmdlines", "read_cmdline_posix", "read_cmdlines_windows"]
