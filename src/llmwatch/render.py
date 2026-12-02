"""ANSI renderer.

No curses, no alternate-screen assumptions, no cursor-position math: every frame
rewrites from the home position, clears to the end of each row, then clears the
remaining rows. That is what makes a shrink safe (the stale-row artifact that
forces people to kill nvtop on Windows) and what makes an ignored resize
impossible, because the size is re-read on every frame.

Colour uses only SGR brightness levels, not ``blink``: Windows Terminal drops
blink, so "flashing red" is drawn as bright-red / dark-red alternating frames,
which works identically on Linux terminals and Windows PowerShell consoles.
"""

from __future__ import annotations

import os
import re
import shutil
from typing import Dict, List, Optional, Sequence

from .state import Series

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

MIN_COLS = 30
COMPACT_COLS = 72
# Three times the plot width used before: the util/temp sparklines are
# the history you actually read, so they earn the width the row has to spare.
SPARK_MAX = 180
RESET = "\x1b[0m"

BOLD = "\x1b[1m"
DIM = "\x1b[2m"
RED = "\x1b[31m"
BRIGHT_RED = "\x1b[1;91m"
GREEN = "\x1b[32m"
YELLOW = "\x1b[33m"
CYAN = "\x1b[36m"
MAGENTA = "\x1b[35m"
GREY = "\x1b[90m"


def visible_len(s: str) -> int:
    return len(ANSI_RE.sub("", s))


def clip(s: str, cols: int) -> str:
    """Truncate to `cols` visible characters, keeping escape sequences intact."""
    if cols <= 0:
        return ""
    out: List[str] = []
    n = 0
    i = 0
    while i < len(s):
        if s[i] == "\x1b":
            m = ANSI_RE.match(s, i)
            if m:
                out.append(m.group(0))
                i = m.end()
                continue
        out.append(s[i])
        n += 1
        if n >= cols:
            break
        i += 1
    return "".join(out)


def pad(s: str, cols: int) -> str:
    d = cols - visible_len(s)
    return s + " " * max(0, d)


def human_mib(value: Optional[float]) -> str:
    if value is None:
        return "?"
    if value >= 1024:
        return "%.1fG" % (value / 1024.0)
    return "%.0fM" % value


def human_elapsed(seconds: Optional[float]) -> str:
    if seconds is None:
        return "-"
    s = int(seconds)
    if s < 60:
        return "%ds" % s
    if s < 3600:
        return "%dm%ds" % (s // 60, s % 60)
    return "%dh%dm" % (s // 3600, (s % 3600) // 60)


def temp_str(c: Optional[float], fahrenheit: bool) -> str:
    if c is None:
        return "?C"
    if fahrenheit:
        return "%.0fF" % (c * 9 / 5 + 32)
    return "%.0fC" % c


def bar(frac: Optional[float], width: int) -> str:
    if frac is None or width <= 0:
        return "-" * width
    filled = int(round(max(0.0, min(1.0, frac)) * width))
    return "█" * filled + "░" * (width - filled)


def terminal_size() -> tuple:
    cols, rows = shutil.get_terminal_size(fallback=(80, 24))
    return max(MIN_COLS, cols), max(6, rows)


class Palette:
    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled

    def c(self, code: str, text: str) -> str:
        if not self.enabled:
            return text
        return code + text + RESET


def color_enabled(cfg_no_color: bool, stream) -> bool:
    if cfg_no_color:
        return False
    env = os.environ.get("NO_COLOR")
    if env:
        return False
    if os.environ.get("TERM", "").lower() in ("dumb", ""):
        return False
    if not getattr(stream, "isatty", lambda: False)():
        return False
    return True


def render_status(view, pal: Palette, cols: int, cfg) -> List[str]:
    act = view.get("activity", {})
    dev_n = len(view["devices"])
    eng_n = len(view.get("engines", []))
    bits = ["llmwatch", "%d GPU%s" % (dev_n, "s" if dev_n != 1 else ""),
            "%d engine%s" % (eng_n, "s" if eng_n != 1 else "")]
    state = act.get("state", "idle")
    el = act.get("elapsed")
    if el is not None:
        bits.append("%s %s" % (state, human_elapsed(el)))
    if view.get("alert_on"):
        bits.append("ALERT")
    line = " · ".join(bits)
    if view.get("alert_on"):
        line = pal.c(BRIGHT_RED if view.get("flash") else RED, line)
    return [clip(BOLD + line if pal.enabled else line, cols)]


def util_colour(pct: Optional[float]) -> str:
    """The shared 75/90 scale, applied per metric: the bar is coloured by how
    full the memory is, the number by how busy the GPU is. Green under 75,
    yellow to 90, red above, grey when the driver reports nothing.
    """
    if pct is None:
        return GREY
    if pct >= 90:
        return RED
    if pct >= 75:
        return YELLOW
    return GREEN


def render_device(dev, series: Dict[str, Series], pal: Palette, cols: int, cfg, wide: bool) -> List[str]:
    name = dev["name"]
    frac = dev["frac"]
    label = dev["index"]
    rows: List[str] = []
    head = "%s %s" % (pal.c(CYAN, pad(label, 7)), clip(name, cols))
    bar_txt, util_txt = bar(frac, 12), ("%.0f%%" % dev["util_pct"] if dev["util_pct"] is not None else "?")
    if pal.enabled:
        bar_txt = pal.c(util_colour(None if frac is None else frac * 100.0), bar_txt)
        util_txt = pal.c(util_colour(dev["util_pct"]), util_txt)
    stat = " ".join([
        "%s %s" % (bar_txt, "%s/%s" % (human_mib(dev["used_mib"]), human_mib(dev["total_mib"]))),
        "util %s" % util_txt,
        temp_str(dev["temp_c"], cfg.get("fahrenheit", False)),
        "%.0fW" % dev["power_w"] if dev["power_w"] is not None else "?W",
    ])
    hot = dev.get("hot")
    if hot:
        head = pal.c(BRIGHT_RED if view_flash(cfg) else RED, head)
    rows.append(head)
    detail = clip(pal.c(DIM, stat), cols)
    rows.append(detail)
    if wide and not cfg.get("no_plot"):
        util_hist = series.get("util")
        temp_hist = series.get("temp")
        if util_hist is not None and cols > 40:
            spark = util_hist.sparkline(min(cols - 6, SPARK_MAX), 0, 100)
            rows.append(clip(GREY + "util  " + spark if pal.enabled else "util  " + spark, cols))
        if temp_hist is not None and cols > 40:
            t = temp_hist.sparkline(min(cols - 7, SPARK_MAX), 25, 100)
            rows.append(clip(GREY + "temp  " + t if pal.enabled else "temp  " + t, cols))
    return rows


def view_flash(cfg) -> bool:
    return bool(cfg.get("_flash"))


def render_engines(view, pal: Palette, cols: int) -> List[str]:
    out: List[str] = [clip(pal.c(BOLD, "ENGINES"), cols)]
    for e in view.get("engines", []):
        bits = [e.family or "process",
                os.path.basename((e.pack or e.model or "-").replace("\\", "/")) or "-",
                e.quant or "-"]
        if e.ctx:
            bits.append("ctx=%s" % e.ctx)
        if e.device_indices:
            bits.append("on " + ",".join(str(i) for i in e.device_indices))
        bits.append(human_mib(e.used_mib))
        bits.append("pid %d" % e.pid)
        out.append(clip("  " + pal.c(MAGENTA, bits[0]) + " " + " ".join(bits[1:]), cols))
    return out


def render_processes(view, pal: Palette, cols: int, limit: int) -> List[str]:
    out: List[str] = [clip(pal.c(BOLD, "PROCESSES"), cols)]
    procs = view.get("processes", [])[:limit]
    for p in procs:
        line = "  %6d  %-16.16s  %8s  %s" % (
            p["pid"], p["name"], human_mib(p["used_mib"]), p.get("device_index", ""))
        out.append(clip(line, cols))
    if not procs:
        out[-1] = clip(pal.c(GREY, "PROCESSES  (none)"), cols)
        out = out[:1]
    return out


def render_alerts(view, pal: Palette, cols: int) -> List[str]:
    if not view.get("alert_on"):
        return []
    code = BRIGHT_RED if view.get("flash") else RED
    out = [clip(pal.c(code, "! ALERT  " + ("threshold crossed" if not view.get("reasons") else "")), cols)]
    for r in view.get("reasons", []):
        out.append(clip(pal.c(code, "  " + r), cols))
    return out


def frame_lines(view, cols: int, rows: int, pal: Palette, cfg) -> List[str]:
    lines: List[str] = []
    lines += render_status(view, pal, cols, cfg)
    wide = cols >= COMPACT_COLS
    for dev in view["devices"]:
        lines += render_device(dev, view["series"].get(dev["index"], {}), pal, cols, cfg, wide)
        if len(lines) >= rows - 2:
            break
    lines += render_alerts(view, pal, cols)
    if cfg.get("show_engines", True):
        lines += render_engines(view, pal, cols)
    if cfg.get("show_processes", True):
        lines += render_processes(view, pal, cols, int(cfg.get("process_max", 10)))
    return [clip(ln, cols) for ln in lines[: max(4, rows)]]


def compose(lines: Sequence[str]) -> str:
    """Home, rewrite every row, clear the rest. No flicker, no ghost rows."""
    out = ["\x1b[H"]
    for ln in lines:
        out.append(ln + "\x1b[K\n")
    out.append("\x1b[J")
    return "".join(out)


__all__ = ["visible_len", "clip", "pad", "bar", "human_mib", "human_elapsed", "temp_str",
           "terminal_size", "color_enabled", "Palette", "frame_lines", "compose",
           "MIN_COLS", "COMPACT_COLS"]
