# GPU monitors for NVIDIA rigs

One repo, three monitors, same data source (`nvidia-smi` CSV queries):

| Path | What it is | Where it runs |
| --- | --- | --- |
| `src/llmwatch/` | `llmwatch` — cross-platform terminal monitor for LLM inference (Python, stdlib only) | Linux terminal, Windows PowerShell, macOS |
| `xaml/VramMonitor/` | the original WPF/XAML desktop app — kept for reference, not required by `llmwatch` | Windows only |
| `xaml/VramMonitor-Tui/` | the original .NET terminal twin of that app | any .NET 8 platform |

`llmwatch` is the successor to the terminal editions: it shares no .NET code, needs
no compiler, and is the one built for multi-GPU LLM rigs.

---

# llmwatch

`nvtop` on Windows (and the .NET terminal twin here) falls apart when several GPUs
are attached: resize the window and the layout stops making sense, which usually
means killing the process. `llmwatch` redraws every frame from the current terminal
width, so shrinking, widening, or rotating the window costs one frame, never a
crash. There is no fixed panel width, no scrolling side panel, and no state that
assumes a particular size.

## What it shows

- One block per GPU, in driver index order: VRAM bar, used/total, utilization %,
  temperature, power draw, and two sparklines (utilization history, temperature
  history). Each sparkline fills the width the row has to spare, to a maximum of
  180 frames, so a wide terminal shows three times the history it used to.
- `ENGINES`: one line per inference process, deduplicated across GPUs. It knows
  strata, llama.cpp, ollama, vLLM, SGLang, text-gen-webui, TGI, TRT-LLM,
  ComfyUI and MLX from the process command line, and recovers the model/pack path,
  quant (`IQ1_M`, `Q4_K_M`, `FP16`, …), context size, and the GPUs a tensor-split
  spans. This is the part `nvtop` never had: the model, its quant, and its context
  window are what you actually want to see during a long inference run.
- `PROCESSES`: per-GPU memory for every process `nvidia-smi` reports, with
  cmdline names that contain commas kept intact.
- `ALERT` block when a GPU crosses a configured threshold (see below).

The VRAM bar and the utilization number share one colour scale (nvtop's): green
under 75%, yellow 75–90%, red 90%+. Colour is dropped automatically when the
stream is not a TTY, when `TERM` is empty or `dumb`, when `NO_COLOR` is set, or
with `-C` / `--no-color`.

## Run it

Linux / macOS:

```bash
python3 -m pip install -e .      # or: python3 -m pip install llmwatch
llmwatch --once                  # single snapshot, then exit
llmwatch                          # live loop, Ctrl-C to quit
```

If the `python3` on your PATH has no pip (a virtualenv or a locked system
interpreter), install into your own environment and put the launcher on PATH:

```bash
python3 -m venv ~/.venvs/llmwatch && ~/.venvs/llmwatch/bin/pip install -e .
ln -s ~/.venvs/llmwatch/bin/llmwatch ~/.local/bin/llmwatch
```

Windows PowerShell:

```powershell
py -m pip install -e .
llmwatch --once
python -m llmwatch --once         # works without the console script too
```

Nothing beyond the Python standard library is required at runtime, and the
terminal itself is the only UI: no window, no TUI framework, no ANSI features
that Windows terminals lack.

## Over-temperature alerts

The headline feature, and it is on by default at 85 °C with an 80 °C floor.
When a GPU crosses the threshold the header line and that GPU's row turn red
(`ALERT` appears in the status line, and the block below spells out why);
dropping back below the floor clears it again. Flashing is drawn as bright-red
alternating with dark-red frames, because Windows Terminal ignores ANSI blink:

```bash
llmwatch --alert-temp 85 --alert-temp-floor 80
```

Hysteresis (`--alert-temp-floor`) is what keeps the red from strobing when a GPU
sits right at the boundary. Same alerts for utilization and power:

```bash
llmwatch --alert-util 95 --alert-power 300
```

`--exit-on-alert` ends the run with exit code 2 the moment a threshold is crossed
— useful in a cron/CI wrapper around a training job.

Alert settings are plain config keys, so the same file works on both platforms:

```bash
llmwatch --write-config llmwatch.json
```

```json
{
  "interval": 0.5,
  "history": 240,
  "alert_on_temp": 85.0,
  "alert_off_temp": 80.0,
  "alert_on_util": null,
  "alert_on_power": null,
  "exit_on_alert": false
}
```

Precedence is defaults < config file (`-c FILE`, or `$LLMWATCH_CONFIG`) <
environment < command line.

| Env var | Key |
| --- | --- |
| `LLMWATCH_INTERVAL` | `interval` |
| `LLMWATCH_TEMP_ALERT` / `LLMWATCH_TEMP_FLOOR` | `alert_on_temp` / `alert_off_temp` |
| `LLMWATCH_UTIL_ALERT` / `LLMWATCH_POWER_ALERT` | `alert_on_util` / `alert_on_power` |
| `LLMWATCH_HISTORY` | `history` |
| `LLMWATCH_PROCESS_MAX` | `process_max` |
| `LLMWATCH_FAHRENHEIT`, `LLMWATCH_NO_COLOR`, `NO_COLOR` | `fahrenheit`, `no_color` |
| `LLMWATCH_SMI` | path to `nvidia-smi` |

Thresholds are in Celsius internally; `--alert-temp 185` means 85 °C when
`--fahrenheit` is on, so Fahrenheit users set Fahrenheit numbers.

## Flags

```
-s, --smi PATH              nvidia-smi to query (explicit path wins; never substituted)
-c, --config FILE           JSON settings
-i, --interval SEC          frame rate (default 0.5)
-d, --delay TENTHS          nvtop-compatible spelling (-d 5 == 0.5 s)
-H, --history FRAMES        sparkline length
-C, --no-color              colours off      --no-ansi    plain newline frames (pipes, logs, CI)
-p, --no-plot               bars and sparklines off (compact)
-f, --fahrenheit            temps in Fahrenheit
--no-engines / --no-processes / --processes-max N / --min-cols N
--alert-temp C / --alert-temp-floor C / --alert-util PCT / --alert-power W
--exit-on-alert             exit 4 as soon as an alert fires
--once                      one snapshot then exit
--json                      one JSON record per frame
--frames N                  stop after N frames
--write-config FILE         dump the effective settings
```

`--json` is meant for LLMs and scripts: one record per frame with
`devices` (`index`, `name`, `used_mib`, `total_mib`, `frac`, `util_pct`, `temp_c`,
`power_w`, `hot`), `engines` (`family`, `model`, `pack`, `quant`, `ctx`, `split`,
`device_indices`, `used_mib`, `pid`), `activity`, `alert_on`, `reasons`, and
`smi_version`. Pair it with `--interval` and a log file to build a reviewable
trace of a whole inference run:

```bash
llmwatch --json --interval 5 >> run.jsonl
```

## Multi-GPU notes

GPU blocks are keyed by UUID, not by index: a device that vanishes between frames
(driver hiccup, OCuLink ribbon loose, a slept GPU) disappears from the next frame
instead of poisoning the layout, and a new one appears. Thresholds, sparklines
and alert text all follow `--fahrenheit`; the JSON record keeps `temp_c` in
Celsius so a script never has to guess the unit.

## Data and limits

NVIDIA only — `nvidia-smi` is the data source. Per-process memory can be
`[Not Supported]` on some drivers, and then it is left blank rather than
guessed. Model/quant/context come from the command line, so an engine started
with unusual flag spellings may show fewer fields; parsing stays conservative and
never invents a value. Temperatures are `nvidia-smi` hotspot readings, not a
long-term average. Nothing here changes clocks, fans, power limits, or drivers:
the tool only reads.

## Development

```bash
python3 run_tests.py                 # or: python3 -m unittest discover -s tests
python3 -m pytest -q                 # same suite, via pytest
python3 -m compileall -q src tests   # syntax gate
```

Tests cover: config precedence, `nvidia-smi` CSV parsing (missing fields, commas,
quotes, `[Not Supported]`), engine cmdline parsing, alert hysteresis,
single-frame redraws at 30/60/120 columns, resize mid-run, `--json` shape, and
the CLI end to end against a fake `nvidia-smi` script — so the suite passes on a
machine with no GPU, and on Windows.

`python3 run_tests.py` exits non-zero on any failure, which is the gate to use
before opening a PR.

Layout: `src/llmwatch/` (`cli`, `config`, `sources`, `engine`, `render`,
`state`, `procinfo`, `version`), `tests/` with `fixtures.py` holding the shared
sample `nvidia-smi` output. `pyproject.toml` builds a wheel and installs the
`llmwatch` console script; `python -m llmwatch` works from a checkout without
installing anything.

## Building the .NET editions (optional)

Both live under `xaml/`, and `xaml/VramMonitor.sln` is the solution that holds
them — open that file in Visual Studio on Windows and build as usual:

```bash
cd xaml/VramMonitor-Tui && dotnet build -c Release
```

```powershell
cd xaml/VramMonitor
dotnet run -c Release
```

`dotnet` is not installed on every development host, and nothing in `xaml/` is
built or tested from Linux: check that tree on a machine with a .NET SDK.
`llmwatch` does not depend on it in any direction.

## License

MIT, see `LICENSE`.
