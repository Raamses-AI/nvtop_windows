"""Command line and frame loop."""

from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from typing import Any, Dict, List, Optional

from . import render as R
from . import sources as S
from .config import DEFAULTS, merge
from .engine import group_by_pid
from .procinfo import read_cmdlines
from .state import Activity, AlertEngine, AlertRule, Series
from .version import __version__

METRICS = ("util", "temp", "power", "frac")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="llmwatch",
        description="GPU/VRAM monitor for LLM inference. Works the same in a "
                    "Linux terminal and a Windows PowerShell console.",
    )
    ap.add_argument("--version", action="store_true", help="print version and exit")
    ap.add_argument("-s", "--smi", default=None, metavar="PATH",
                    help="path to nvidia-smi (default: probe PATH, then "
                         "C:\\Windows\\System32\\nvidia-smi.exe)")
    ap.add_argument("--backend", default=None, metavar="NAME",
                    help="data source: nvidia, amd (rocm-smi), or auto "
                         "(default: auto, prefers nvidia)")
    ap.add_argument("-c", "--config", default="", metavar="FILE", help="JSON settings file")
    ap.add_argument("-i", "--interval", type=float, default=None, metavar="SEC",
                    help="seconds per frame (0.5 default)")
    ap.add_argument("-d", "--delay", type=float, default=None, metavar="TENTHS",
                    help="nvtop-compatible delay in tenths of a second")
    ap.add_argument("-H", "--history", type=int, default=None, metavar="FRAMES")
    ap.add_argument("-C", "--no-color", action="store_true", default=None)
    ap.add_argument("--no-ansi", action="store_true", default=None,
                    help="plain text frames (piping, log capture, tests)")
    ap.add_argument("-p", "--no-plot", action="store_true", default=None,
                    help="drop the sparkline rows (nvtop-compatible)")
    ap.add_argument("-f", "--fahrenheit", action="store_true", default=None,
                    help="show temperatures in Fahrenheit (nvtop-compatible)")
    ap.add_argument("--no-processes", action="store_true", default=None)
    ap.add_argument("--no-engines", action="store_true", default=None)
    ap.add_argument("--processes-max", type=int, default=None, metavar="N")
    ap.add_argument("--min-cols", type=int, default=None, metavar="N")
    ap.add_argument("--alert-temp", type=float, default=None, metavar="C",
                    help="alert when GPU temp reaches C (default 85; 0 disables)")
    ap.add_argument("--alert-temp-floor", type=float, default=None, metavar="C",
                    help="clear the alert when temp drops to C (hysteresis)")
    ap.add_argument("--alert-util", type=float, default=None, metavar="PCT")
    ap.add_argument("--alert-power", type=float, default=None, metavar="W")
    ap.add_argument("--exit-on-alert", action="store_true", default=None,
                    help="exit 2 while alerting: use it in cron or CI")
    ap.add_argument("--once", action="store_true", default=None, help="one snapshot, then exit")
    ap.add_argument("--json", action="store_true", default=None, help="one JSON record per frame")
    ap.add_argument("--frames", type=int, default=None, metavar="N", help="stop after N frames")
    ap.add_argument("--write-config", metavar="FILE", default=None,
                    help="write the effective settings to FILE and exit")
    return ap


def overrides_from_args(args: argparse.Namespace) -> Dict[str, Any]:
    return {
        "interval": args.interval if args.interval is not None else
                    (args.delay / 10.0 if args.delay is not None else None),
        "history": args.history,
        "no_color": args.no_color or None,
        "no_ansi": args.no_ansi or None,
        "no_plot": args.no_plot or None,
        "fahrenheit": args.fahrenheit or None,
        "process_max": args.processes_max,
        "show_processes": False if args.no_processes else None,
        "show_engines": False if args.no_engines else None,
        "min_cols": args.min_cols,
        "alert_on_temp": args.alert_temp if args.alert_temp is not None else None,
        "alert_off_temp": args.alert_temp_floor,
        "alert_on_util": args.alert_util,
        "alert_on_power": args.alert_power,
        "exit_on_alert": args.exit_on_alert or None,
        "once": args.once or None,
        "json_out": args.json or None,
        "frames": args.frames,
        "config_path": args.config or None,
    }


def make_source(smi_path: Optional[str], backend: Optional[str] = None):
    """Resolve --smi/--backend into a live source object, or None.

    --backend decides which monitor to speak; --smi then overrides *where*
    that monitor lives (an explicit path is never substituted). With no
    --backend, auto probes NVIDIA first and falls back to AMD, so an
    AMD-only host works out of the box and mixed rigs keep the old behaviour.
    """
    if backend is None:
        backend = S.select_backend(explicit_path=smi_path, wanted=None)
    if backend == "amd":
        from .amd import RocmSource

        exe = S.probe(smi_path, backend="amd")
        return RocmSource(exe=exe) if exe else None
    exe = S.probe(smi_path, backend="nvidia" if backend is None else backend)
    return S.SmiSource(exe=exe) if exe else None


def alert_rules(cfg: Dict[str, Any]) -> List[AlertRule]:
    rules: List[AlertRule] = []
    if cfg.get("alert_on_temp"):
        fahr = bool(cfg.get("fahrenheit"))
        rules.append(AlertRule("temp", "temp", float(cfg["alert_on_temp"]),
                               "F" if fahr else "C", _none_float(cfg, "alert_off_temp")))
    if cfg.get("alert_on_util"):
        rules.append(AlertRule("util", "util", float(cfg["alert_on_util"]), "%", _none_float(cfg, "alert_off_util")))
    if cfg.get("alert_on_power"):
        rules.append(AlertRule("power", "power", float(cfg["alert_on_power"]), "W", _none_float(cfg, "alert_off_power")))
    return rules


def _none_float(cfg: Dict[str, Any], key: str) -> Optional[float]:
    raw = cfg.get(key)
    if raw is None:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def device_dicts(snap: S.Snapshot) -> List[Dict[str, Any]]:
    out = []
    for d in snap.devices:
        out.append({
            "index": d.index, "uuid": d.uuid, "name": d.name,
            "used_mib": d.used_mib, "total_mib": d.total_mib, "free_mib": d.free_mib,
            "util_pct": d.util_pct, "temp_c": d.temp_c, "power_w": d.power_w,
            "power_limit_w": d.power_limit_w, "frac": d.frac, "hot": False,
        })
    return out


def temp_reading(c: Optional[float], fahrenheit: bool) -> Optional[float]:
    """Temp in the unit the user is looking at.

    Thresholds and the temperature sparkline follow ``--fahrenheit``, so
    ``--fahrenheit --alert-temp 185`` means what it looks like. The JSON record
    keeps ``temp_c`` in Celsius either way: machine readers should not have to
    guess which unit a number is in.
    """
    if c is None:
        return None
    return c * 9.0 / 5.0 + 32.0 if fahrenheit else c


def update_series(store: Dict[str, Dict[str, Series]], dev: Dict[str, Any], cfg: Dict[str, Any]) -> None:
    hist = store.setdefault(dev["index"], {})
    for key, value in (("util", dev["util_pct"]), ("temp", temp_reading(dev["temp_c"], bool(cfg.get("fahrenheit")))),
                       ("power", dev["power_w"]), ("frac", dev["frac"])):
        series = hist.get(key)
        if series is None:
            series = Series(int(cfg["history"]))
            hist[key] = series
        series.push(value)


def build_view(snap: S.Snapshot, store: Dict[str, Dict[str, Series]], activity: Activity,
               alerts: AlertEngine, cfg: Dict[str, Any], ts: float, cmdlines: Dict[int, str]) -> Dict[str, Any]:
    devices = device_dicts(snap)
    index_by_uuid = {d["uuid"]: d["index"] for d in devices}
    for d in devices:
        update_series(store, d, cfg)

    activity.update(ts, max((d["util_pct"] or 0.0 for d in devices), default=None),
                    sum((d["power_w"] or 0.0 for d in devices)))

    fahr = bool(cfg.get("fahrenheit"))
    readings = {d["index"]: {"temp": temp_reading(d["temp_c"], fahr), "util": d["util_pct"], "power": d["power_w"]}
                for d in devices}
    reasons = alerts.evaluate(readings) if alerts.rules else []
    alerts.step(reasons)
    for d in devices:
        d["hot"] = any(r.startswith(d["index"]) for r in reasons)

    engines = group_by_pid(snap.processes, cmdlines, index_by_uuid)
    procs = []
    for p in snap.processes:
        procs.append({
            "pid": p.pid, "name": p.name, "used_mib": p.used_mib,
            "device_index": index_by_uuid.get(p.uuid, "?"),
            "cmdline": cmdlines.get(p.pid, p.cmdline),
        })

    return {
        "devices": devices,
        "series": store,
        "engines": engines,
        "processes": procs,
        "activity": {"state": activity.state, "elapsed": activity.elapsed(ts)},
        "alert_on": alerts.on,
        "flash": alerts.flashing(),
        "reasons": reasons,
        "error": snap.error,
        "ts": ts,
        "smi_version": snap.smi_version,
        "backend": snap.backend,
    }


def json_record(view: Dict[str, Any]) -> str:
    out = {k: view[k] for k in ("ts", "backend", "smi_version", "error", "alert_on", "reasons", "activity")}
    out["devices"] = [{k: d[k] for k in
                      ("index", "name", "used_mib", "total_mib", "util_pct", "temp_c", "power_w", "frac", "hot")}
                      for d in view["devices"]]
    out["engines"] = [{"pid": e.pid, "family": e.family, "model": e.model, "quant": e.quant,
                     "pack": e.pack, "ctx": e.ctx, "split": e.split,
                     "device_indices": e.device_indices, "used_mib": e.used_mib}
                    for e in view["engines"]]
    return json.dumps(out, sort_keys=True)


def frame_text(view: Dict[str, Any], cfg: Dict[str, Any], cols: int, rows: int, pal: R.Palette) -> List[str]:
    cfg["_flash"] = bool(view["flash"])
    lines = R.frame_lines(view, cols, rows, pal, cfg)
    if view.get("error"):
        lines.insert(1, "! %s" % view["error"])
    return lines


def install_winch(nudge: List[bool]) -> None:
    """Flag a resize so the loop can redraw immediately (Windows has no SIGWINCH;
    there the size is simply re-read on the next frame, which is why nothing here
    depends on the signal)."""
    if not hasattr(signal, "SIGWINCH"):
        return
    try:
        signal.signal(signal.SIGWINCH, lambda *_: nudge.__setitem__(0, True))
    except (OSError, ValueError):
        pass


def paced_sleep(seconds: float, nudge: List[bool]) -> None:
    """Sleep out the interval in small steps so a resize can cut it short."""
    if seconds <= 0:
        return
    step = min(0.05, seconds)
    slept = 0.0
    while slept < seconds:
        if nudge[0]:
            return
        time.sleep(step)
        slept += step


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(sys.argv[1:] if argv is None else list(argv))
    if args.version:
        print("llmwatch %s" % __version__)
        return 0

    cfg = merge(overrides_from_args(args), args.config)
    if args.write_config:
        from .config import write_config

        write_config(args.write_config, {k: v for k, v in cfg.items() if k in DEFAULTS})
        print("wrote %s" % args.write_config)
        return 0

    try:
        backend = S.backend_of(args.backend)
    except ValueError as exc:
        print("llmwatch: %s" % exc, file=sys.stderr)
        return 3
    source = make_source(args.smi, backend)
    if source is None:
        if args.smi:
            print("llmwatch: nvidia-smi not found at %s. Pass --smi PATH or "
                  "install the NVIDIA driver." % args.smi, file=sys.stderr)
        else:
            wanted = backend or "auto"
            print("llmwatch: no GPU monitor found for backend %r. "
                  "Install the NVIDIA or AMD driver, pass --smi PATH, or pick "
                  "--backend nvidia|amd." % wanted, file=sys.stderr)
        return 3
    store: Dict[str, Dict[str, Series]] = {}
    activity = Activity()
    alerts = AlertEngine(rules=alert_rules(cfg))
    pal = R.Palette(R.color_enabled(bool(cfg["no_color"]), sys.stdout))
    ansi = bool(sys.stdout.isatty()) and not cfg.get("no_ansi")

    nudge = [False]
    install_winch(nudge)

    frames = 0
    rc = 0
    try:
        while True:
            snap = source.snapshot()
            pids = {p.pid for p in snap.processes}
            cmdlines = read_cmdlines(pids) if pids else {}
            ts = time.time()
            view = build_view(snap, store, activity, alerts, cfg, ts, cmdlines)
            cols, rows = R.terminal_size()

            if cfg["json_out"]:
                print(json_record(view))
            elif cfg["once"]:
                print("\n".join(frame_text(view, cfg, cols, rows, pal)))
            elif ansi:
                sys.stdout.write(R.compose(frame_text(view, cfg, cols, rows, pal)))
                sys.stdout.flush()
            else:
                print("\n".join(frame_text(view, cfg, cols, rows, pal)))
                if cfg["frames"] is None or frames + 1 < int(cfg["frames"]):
                    print("")

            if alerts.on and cfg["exit_on_alert"]:
                rc = 2
            if cfg["once"]:
                break
            frames += 1
            if cfg["frames"] is not None and frames >= int(cfg["frames"]):
                break
            paced_sleep(float(cfg["interval"]), nudge)
    except KeyboardInterrupt:
        return rc if rc else 130
    if alerts.on and cfg["exit_on_alert"]:
        return 2
    return rc


__all__ = ["main", "build_parser", "build_view", "json_record", "alert_rules", "device_dicts",
           "update_series", "frame_text", "overrides_from_args", "make_source", "METRICS"]
