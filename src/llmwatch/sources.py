"""GPU data sources.

The only hard dependency is ``nvidia-smi``, which ships with the NVIDIA driver
on both Linux (``/usr/bin/nvidia-smi``) and Windows
(``C:\\Windows\\System32\\nvidia-smi.exe``). Parsing is strict about the two
things that break naive parsers: the free-form text field is asked for LAST,
and CRLF line endings from Windows are normalised.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

DEV_FIELDS = (
    "index,uuid,name,memory.used,memory.total,memory.free,"
    "utilization.gpu,temperature.gpu,power.draw,power.limit"
)
PROC_FIELDS = "pid,gpu_uuid,used_memory,process_name"

# Backends in preference order for --backend auto. NVIDIA first because
# mixed rigs (the kind this tool grew up on) run NVIDIA inference; --backend
# amd forces the ROCm side on such hosts.
BACKENDS = ("nvidia", "amd")
_BACKEND_ENV = "LLMWATCH_BACKEND"

_MISSING = {"", "not supported", "n/a", "na", "null", "none", "err", "err?", "?"}


def num(raw: str) -> Optional[float]:
    """nvidia-smi returns '[Not Supported]' or 'N/A' for many VM/WSL fields."""
    s = (raw or "").strip().strip("[]").strip()
    if s.lower() in _MISSING:
        return None
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return None


@dataclass
class Device:
    index: str = ""
    uuid: str = ""
    name: str = ""
    used_mib: Optional[float] = None
    total_mib: Optional[float] = None
    free_mib: Optional[float] = None
    util_pct: Optional[float] = None
    temp_c: Optional[float] = None
    power_w: Optional[float] = None
    power_limit_w: Optional[float] = None

    @property
    def frac(self) -> Optional[float]:
        if not self.total_mib:
            return None
        if self.used_mib is None:
            return None
        return max(0.0, min(1.0, self.used_mib / self.total_mib))


@dataclass
class Process:
    pid: int = 0
    uuid: str = ""
    used_mib: Optional[float] = None
    name: str = ""
    cmdline: str = ""


@dataclass
class Snapshot:
    devices: List[Device] = field(default_factory=list)
    processes: List[Process] = field(default_factory=list)
    error: str = ""
    smi_version: str = ""
    backend: str = "nvidia"


def _lines(text: str) -> List[str]:
    text = text.lstrip("").replace("\r\n", "\n").replace("\r", "\n")
    return [ln for ln in text.split("\n") if ln.strip()]


def _fields(line: str, count: int) -> List[str]:
    """Split into `count` columns, keeping commas inside the LAST field.

    nvidia-smi wraps a field that contains a comma in double quotes; the quotes
    come off here so a process name arrives exactly as the driver reported it.
    """
    parts = [p.strip().strip('"') for p in line.split(",", count - 1)]
    if len(parts) < count:
        return []
    return parts


def parse_devices(text: str) -> List[Device]:
    out: List[Device] = []
    for line in _lines(text):
        f = _fields(line, 10)
        if not f:
            continue
        d = Device(
            index=f[0],
            uuid=f[1],
            name=f[2],
            used_mib=num(f[3]),
            total_mib=num(f[4]),
            free_mib=num(f[5]),
            util_pct=num(f[6]),
            temp_c=num(f[7]),
            power_w=num(f[8]),
            power_limit_w=num(f[9]),
        )
        if not d.index.startswith("GPU"):
            d.index = "GPU " + d.index
        out.append(d)
    return out


def parse_processes(text: str) -> List[Process]:
    out: List[Process] = []
    for line in _lines(text):
        f = _fields(line, 4)
        if not f:
            continue
        try:
            pid = int(f[0])
        except ValueError:
            continue
        name = f[3]
        short = os.path.basename(name.replace("\\", "/"))
        out.append(
            Process(pid=pid, uuid=f[1], used_mib=num(f[2]), name=short or name, cmdline=name)
        )
    return out


def probe(explicit: Optional[str] = None, backend: Optional[str] = None) -> Optional[str]:
    """Return a runnable GPU monitor path, or None.

    backend "amd" probes rocm-smi (see llmwatch.amd); anything else probes
    nvidia-smi. An explicit path is a command, not a hint: never substitute
    another binary behind the user's back.
    """
    if backend == "amd":
        from .amd import probe as amd_probe

        return amd_probe(explicit)
    if explicit:
        # An explicit path is a command, not a hint: never substitute another
        # binary behind the user's back.
        return explicit if os.path.exists(explicit) else None
    cands: Sequence[str] = []
    if os.environ.get("LLMWATCH_SMI"):
        cands.append(os.environ["LLMWATCH_SMI"])
    cands += ["nvidia-smi", r"C:\Windows\System32\nvidia-smi.exe", "/usr/bin/nvidia-smi"]
    for c in cands:
        if os.path.isabs(c):
            if os.path.exists(c):
                return c
            continue
        found = shutil.which(c)
        if found:
            return found
    return None


def backend_of(name: Optional[str]) -> Optional[str]:
    """Validate a backend name; None stays None (meaning "auto")."""
    if name is None:
        return None
    name = name.strip().lower()
    if name in ("", "auto"):
        return None
    if name not in BACKENDS:
        raise ValueError("unknown backend %r (choose from: %s)"
                         % (name, ", ".join(BACKENDS)))
    return name


def select_backend(explicit_path: Optional[str] = None,
                   wanted: Optional[str] = None) -> Optional[str]:
    """Pick "nvidia" or "amd" from what is actually on this host.

    With no --backend, an explicit --smi path is assumed to be nvidia-smi.
    An explicitly requested backend still applies to that path (an AMD host
    can point --smi at its rocm-smi while LLMWATCH_BACKEND says amd).
    Otherwise LLMWATCH_BACKEND / --backend decide; "auto" (the default)
    prefers NVIDIA and falls back to AMD, so a mixed rig keeps its old
    behaviour until asked otherwise.
    """
    wanted = backend_of(wanted if wanted is not None
                        else os.environ.get(_BACKEND_ENV))
    if explicit_path:
        if os.path.exists(explicit_path):
            return wanted or "nvidia"
        return None
    if wanted is None:
        order = BACKENDS
    else:
        order = (wanted,)
    for name in order:
        if probe(name):
            return name
    return None


class SmiSource:
    """Runs nvidia-smi with an argument list (never a shell string)."""

    def __init__(self, exe: Optional[str] = None, timeout: float = 5.0) -> None:
        self.exe = exe
        self.timeout = timeout

    def _run(self, args: Sequence[str]) -> str:
        assert self.exe, "no nvidia-smi resolved"
        try:
            p = subprocess.run(
                [self.exe] + list(args),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=self.timeout,
            )
        except FileNotFoundError:
            raise SourceError("nvidia-smi not found at %s" % self.exe)
        except subprocess.TimeoutExpired:
            raise SourceError("nvidia-smi timed out after %.1fs" % self.timeout)
        out = (p.stdout or b"").decode("utf-8", "replace")
        if p.returncode != 0:
            err = (p.stderr or b"").decode("utf-8", "replace").strip()
            raise SourceError("nvidia-smi exit %d%s" % (p.returncode, ": " + err if err else ""))
        return out

    def version(self) -> str:
        try:
            text = self._run(["--version"])
        except SourceError:
            return ""
        for line in _lines(text):
            if line.lower().startswith("nvidia system management"):
                continue
            return line
        return ""

    def snapshot(self) -> Snapshot:
        snap = Snapshot()
        try:
            snap.devices = parse_devices(
                self._run(["--query-gpu=" + DEV_FIELDS, "--format=csv,noheader,nounits"])
            )
            snap.processes = parse_processes(
                self._run(["--query-compute-apps=" + PROC_FIELDS, "--format=csv,noheader,nounits"])
            )
            snap.smi_version = self.version()
        except SourceError as exc:
            snap.error = str(exc)
        return snap


class SourceError(RuntimeError):
    """Raised for a failed or missing data source; the UI shows a banner."""


__all__ = ["Device", "Process", "Snapshot", "SmiSource", "SourceError", "probe", "num"]
