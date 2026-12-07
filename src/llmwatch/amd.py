"""AMD GPU data source: the ``rocm-smi`` backend.

``nvidia-smi`` is NVIDIA-only. On ROCm hosts the same information comes from
``rocm-smi`` (ships with the ROCm stack; also a small standalone script), and
this module speaks the same language the NVIDIA source does: text in,
``Device``/``Process`` rows out, so rendering, alerts and engine detection are
shared with no AMD-specific UI.

rocm-smi has no single machine-readable dump, so the snapshot is assembled
from small queries, one per section::

    rocm-smi --showuse --showmeminfo vram --showtemp --showpower --showproductname

Every line looks like ``GPU[3] : Metric (unit): value``; sections are told
apart by which metric they name, and the metric name is everything before the
LAST colon (names contain no colons, but values might). Values are
normalised here: bytes become MiB, temperatures become Celsius, ``N/A``
becomes ``None`` — never zero, because a missing reading is not a free one.

Known quirk: some rocm-smi versions do not report a GPU's UUID, so devices
are keyed by their index string (``GPU 0``) and processes carry the index
label directly; the ``--showpidgpus`` section is used to pin a process to a
specific GPU when it is available.

Everything is pure string parsing so the suite needs no AMD hardware.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from typing import Dict, List, Optional, Sequence

from .sources import Device, Process

DEV_ARGS = ["--showuse", "--showmeminfo", "vram", "--showtemp", "--showpower",
            "--showproductname"]

_GPU_RE = re.compile(r"GPU\[(\d+)\]")
# GPU(s) column may list several GPUs ("0" or "0,1"); the rest of the row is
# positional: VRAM used, SDMA used, CU occupancy. GPU indices never contain
# spaces, so the list must not swallow the VRAM number beside it.
_PIDS_ROW_RE = re.compile(r"^(\d+)\s+(\S+)\s+([\d,]+)\s+(\d+)\s+(\d+)\s*(\d*)\s*$")
_PIDGPUS_ROW_RE = re.compile(r"^(\d+)\s+(\d+)\s*(.*)$")
_NAME_KEYS = ("card series", "card model")


def _lines(text: str) -> List[str]:
    text = text.lstrip("").replace("\r\n", "\n").replace("\r", "\n")
    return [ln for ln in text.split("\n") if ln.strip()]


def _metric(line: str) -> Optional[tuple]:
    """``GPU[i] : Metric (unit): value`` -> (gpu_index, metric_name, value).

    Split on the LAST colon: the metric name holds the unit in parens, not a
    colon, while a value never contains one.
    """
    m = _GPU_RE.search(line)
    if not m:
        return None
    head, sep, value = line.rpartition(":")
    if not sep:
        return None
    label = head.split(":", 1)[-1].strip()  # drop the "GPU[i]" prefix
    if not label:
        return None
    return int(m.group(1)), label.lower(), value.strip()


def _num(raw: Optional[str]) -> Optional[float]:
    if raw is None:
        return None
    s = raw.strip().rstrip("Cc").strip()
    if not s or s.lower() in ("n/a", "na", "none", "null", "unknown", "err"):
        return None
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return None


def parse_use(text: str) -> Dict[int, Optional[float]]:
    out: Dict[int, Optional[float]] = {}
    for line in _lines(text):
        hit = _metric(line)
        if hit and "gpu use" in hit[1]:
            out[hit[0]] = _num(hit[2])
    return out


def parse_meminfo(text: str) -> Dict[int, Dict[str, Optional[float]]]:
    """``GPU[i] : VRAM Total/Used Memory (B)`` -> {idx: {"total":, "used":}} in MiB.

    rocm-smi reports VRAM in bytes; everything downstream works in MiB.
    """
    out: Dict[int, Dict[str, Optional[float]]] = {}
    for line in _lines(text):
        hit = _metric(line)
        if not hit:
            continue
        idx, name, value = hit
        if "vram total memory" in name:
            key, mib = "total", _num(value)
        elif "vram total used" in name:
            key, mib = "used", _num(value)
        else:
            continue
        if mib is not None:
            mib /= 1024.0 * 1024.0  # bytes -> MiB
        out.setdefault(idx, {})[key] = mib
    return out


def parse_temp(text: str) -> Dict[int, Optional[float]]:
    """Edge temperature preferred (it is what nvidia-smi's hotspot reads like);
    junction/memory are the fallback, any unlabelled sensor last."""
    edge: Dict[int, Optional[float]] = {}
    junction: Dict[int, Optional[float]] = {}
    other: Dict[int, Optional[float]] = {}
    for line in _lines(text):
        hit = _metric(line)
        if not hit or "temperature" not in hit[1]:
            continue
        idx, name, value = hit
        temp = _num(value)
        if temp is None:
            continue
        if "edge" in name:
            edge[idx] = temp
        elif "junction" in name or "sensor #" in name:
            junction[idx] = temp
        else:
            other.setdefault(idx, temp)
    return _first_of(edge, junction, other)


def _first_of(*maps: Dict[int, Optional[float]]) -> Dict[int, Optional[float]]:
    out: Dict[int, Optional[float]] = {}
    keys = set()
    for m in maps:
        keys.update(m)
    for idx in keys:
        for m in maps:
            if idx in m and m[idx] is not None:
                out[idx] = m[idx]
                break
    return out


def parse_power(text: str) -> Dict[int, Optional[float]]:
    out: Dict[int, Optional[float]] = {}
    for line in _lines(text):
        hit = _metric(line)
        if not hit:
            continue
        idx, name, value = hit
        if "package power" in name:
            out[idx] = _num(value)
    return out


def parse_product(text: str) -> Dict[int, str]:
    """Card series preferred, then model. A GPU may report model before
    series, so the first pass collects models and the second overwrites with
    series when present."""
    out: Dict[int, str] = {}
    for line in _lines(text):
        hit = _metric(line)
        if not hit:
            continue
        idx, name, value = hit
        if "card model" in name and idx not in out:
            out[idx] = value
        elif "card series" in name:
            out[idx] = value  # series wins regardless of order
    return out


def parse_version(text: str) -> str:
    """``ROCM-SMI version: 2.0.0+...`` / ``ROCM-SMI-LIB version: 6.1.0``.

    Older rocm-smi prints no version; that is an empty string, not an error.
    The library version is preferred: it names the ROCm release the tool was
    built against, which is what an operator debugging a driver mismatch needs.
    """
    fallback = ""
    for line in _lines(text):
        low = line.lower()
        value = line.split(":", 1)[-1].strip()
        # The lib form can be spelled "rocm-smi lib" or "rocm-smi-lib"; the
        # plain "rocm-smi version" line appears first in the output, so the
        # lib form must win regardless of line order.
        if "rocm-smi lib version" in low or "rocm-smi-lib version" in low:
            return value
        if "rocm-smi version" in low and not fallback:
            fallback = value
    return fallback


def parse_pids(text: str) -> List[Process]:
    """``--showpids`` rows: PID, name, GPU(s), VRAM used, SDMA, CU occupancy.

    The GPU(s) column can name several GPUs ("0,1" or "0 1"); each one becomes
    its own row so a tensor-split engine shows per-GPU memory like NVML does.
    Bytes become MiB; an unusable number is None rather than zero.
    """
    out: List[Process] = []
    for line in _lines(text):
        m = _PIDS_ROW_RE.match(line.strip())
        if not m:
            continue
        pid, name, gpus, vram = m.group(1), m.group(2), m.group(3), m.group(4)
        used = _num(vram)
        if used is not None:
            used /= 1024.0 * 1024.0
        for gpu in re.split(r"[,\s]+", gpus):
            if not gpu.isdigit():
                continue
            out.append(Process(pid=int(pid), uuid="gpu:" + gpu, used_mib=used,
                               name=name, cmdline=name))
    return out


def parse_pidgpus(text: str) -> Dict[int, List[int]]:
    """``--showpidgpus`` rows: PID, GPU index, rest. Empty dict when the
    section is missing — then --showpids rows keep their own GPU labels."""
    out: Dict[int, List[int]] = {}
    seen = False
    for line in _lines(text):
        low = line.lower()
        if "gpu(s)" in low or "process" in low and "gpu" in low:
            seen = True
            continue
        m = _PIDGPUS_ROW_RE.match(line.strip())
        if not m:
            continue
        pid, gpu = m.group(1), m.group(2)
        if pid.isdigit() and gpu.isdigit():
            out.setdefault(int(pid), []).append(int(gpu))
    return out if seen else {}


def build_devices(dev_text: str, proc_text: str) -> List[Device]:
    """Merge every section into Device rows.

    The device list comes from the GPU indices that appear anywhere in the
    product/use/meminfo sections, so a GPU with no product name still shows.
    """
    use = parse_use(dev_text)
    mem = parse_meminfo(dev_text)
    temp = parse_temp(dev_text)
    power = parse_power(dev_text)
    names = parse_product(dev_text)

    indices = sorted(set(use) | set(mem) | set(temp) | set(power) | set(names))
    devices: List[Device] = []
    for idx in indices:
        memory = mem.get(idx, {})
        total = memory.get("total")
        used = memory.get("used")
        free = None if (total is None or used is None) else max(0.0, total - used)
        devices.append(Device(
            index="GPU %d" % idx,
            uuid="gpu:%d" % idx,  # rocm-smi versions disagree on exposing UUIDs
            name=names.get(idx, "AMD GPU %d" % idx),
            used_mib=used,
            total_mib=total,
            free_mib=free,
            util_pct=use.get(idx),
            temp_c=temp.get(idx),
            power_w=power.get(idx),
            power_limit_w=None,  # rocm-smi does not report a power cap per GPU
        ))
    return devices


def build_processes(dev_text: str, proc_text: str) -> List[Process]:
    """Processes with the device labels --showpidgpus gave them, when present.

    A process whose GPUs are unknown keeps the --showpids labels; the label
    then has to match a device index string for the row to bind to a GPU.
    """
    procs = parse_pids(proc_text)
    pidgpus = parse_pidgpus(proc_text)
    if not pidgpus:
        return procs
    by_pid: Dict[int, List[Process]] = {}
    for p in procs:
        by_pid.setdefault(p.pid, []).append(p)
    out: List[Process] = []
    for pid, rows in by_pid.items():
        gpus = pidgpus.get(pid)
        if not gpus:
            out.extend(rows)
            continue
        for gpu in gpus:
            used = rows[0].used_mib if rows else None
            out.append(Process(pid=pid, uuid="gpu:%d" % gpu, used_mib=used,
                               name=rows[0].name if rows else "",
                               cmdline=rows[0].cmdline if rows else ""))
    return out


def probe(explicit: Optional[str] = None) -> Optional[str]:
    """Return a runnable rocm-smi path, or None. Same contract as the
    nvidia probe: an explicit path is never substituted."""
    if explicit:
        return explicit if os.path.exists(explicit) else None
    env = os.environ.get("LLMWATCH_SMI_AMD")
    cands: Sequence[str] = []
    if env:
        cands.append(env)
    cands += ["rocm-smi", "/opt/rocm/bin/rocm-smi"]
    for c in cands:
        if os.path.isabs(c):
            if os.path.exists(c):
                return c
            continue
        found = shutil.which(c)
        if found:
            return found
    return None


class RocmSource:
    """Runs rocm-smi with argument lists (never a shell string)."""

    def __init__(self, exe: Optional[str] = None, timeout: float = 5.0) -> None:
        self.exe = exe
        self.timeout = timeout

    def _run(self, args: Sequence[str]) -> str:
        assert self.exe, "no rocm-smi resolved"
        try:
            p = subprocess.run(
                [self.exe] + list(args),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=self.timeout,
            )
        except FileNotFoundError:
            raise SourceError("rocm-smi not found at %s" % self.exe)
        except subprocess.TimeoutExpired:
            raise SourceError("rocm-smi timed out after %.1fs" % self.timeout)
        out = (p.stdout or b"").decode("utf-8", "replace")
        if p.returncode != 0:
            err = (p.stderr or b"").decode("utf-8", "replace").strip()
            raise SourceError("rocm-smi exit %d%s" % (p.returncode, ": " + err if err else ""))
        return out

    def version(self) -> str:
        try:
            text = self._run(["--version"])
        except SourceError:
            return ""
        return parse_version(text)

    def snapshot(self):
        from .sources import Snapshot

        snap = Snapshot()
        snap.backend = "amd"
        try:
            dev_text = self._run(DEV_ARGS)
            snap.devices = build_devices(dev_text, "")
            try:
                proc_text = self._run(["--showpids"])
            except SourceError:
                # Some rocm-smi builds lack --showpids (older stacks): the
                # GPUs still matter more than the process list.
                proc_text = ""
            snap.processes = build_processes(dev_text, proc_text)
            snap.smi_version = self.version()
        except SourceError as exc:
            snap.error = str(exc)
        return snap


class SourceError(RuntimeError):
    """Raised for a failed or missing data source; the UI shows a banner."""


__all__ = ["RocmSource", "SourceError", "probe", "DEV_ARGS",
           "parse_use", "parse_meminfo", "parse_temp", "parse_power",
           "parse_product", "parse_version", "parse_pids", "parse_pidgpus",
           "build_devices", "build_processes"]