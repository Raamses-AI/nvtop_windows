# nvtop Windows VRAM Monitor

A live GPU monitor inspired by `nvtop`, with a Windows WPF desktop app and a cross-platform terminal edition. It shows per-GPU memory usage, utilization, temperature, recent history, and compute processes reported by NVIDIA's `nvidia-smi`.

## Features

- One panel per NVIDIA GPU, with a live VRAM bar and rolling usage graph.
- GPU utilization history, temperature, and current process VRAM usage.
- nvtop-style colors: green below 75%, yellow from 75%, red from 90%.
- Configurable polling interval and history length.
- Windows GUI in WPF/XAML; terminal twin shares the same GPU-query/parser code.

## Requirements

- NVIDIA GPU with a current NVIDIA driver and `nvidia-smi` available on `PATH`.
- .NET 8 SDK to build either project.
- Windows 10/11 to run the WPF app. WPF is Windows-only.

No CUDA toolkit is needed. The app queries `nvidia-smi`; it does not install drivers or change GPU settings.

## Windows desktop app

Open `VramMonitor/VramMonitor.csproj` in Visual Studio 2022, or build and run from PowerShell:

```powershell
cd VramMonitor
dotnet run -c Release
```

Keys: `Esc` exits, `Space` pauses/resumes polling, and `R` retries after a query error. The title bar summarizes current GPU usage.

Optional command-line settings:

```powershell
VramMonitor.exe --interval=500
VramMonitor.exe --history=300
VramMonitor.exe --exe="D:\tools\nvidia-smi.exe"
```

`--interval` is milliseconds (200–60000; default 1000). `--history` is the number of samples (10–10000; default 120). The default history is about two minutes at a one-second polling interval.

## Terminal edition (Linux, Windows, macOS)

The terminal app works wherever .NET 8 and `nvidia-smi` are available. On Linux:

```bash
cd VramMonitor-Tui
dotnet build -c Release
./bin/Release/net8.0/vram-tui
```

Or run the built DLL with `dotnet bin/Release/net8.0/vram-tui.dll`. Press `Ctrl-C` to exit. The terminal twin reuses `VramMonitor/NvSmi.cs` and displays compact bar graphs and sparklines instead of the WPF charts.

## Data and limitations

The monitor reads device and compute-process data using `nvidia-smi` CSV queries. It supports NVIDIA GPUs only; it does not provide AMD or Intel telemetry. Some GPUs/drivers may not report every field or per-process memory, in which case the UI shows the available data rather than inventing values. GPU utilization is the instantaneous value reported by the driver, not a long-term average.

## Project layout

- `VramMonitor/` — Windows WPF/XAML application.
- `VramMonitor-Tui/` — terminal monitor, sharing the `NvSmi.cs` data source.
- `VramMonitor/NvSmi.cs` — `nvidia-smi` probing and CSV parsing.
- `VramMonitor/GPUPanelView.*` — per-GPU bar, graphs, and process display.
- `VramMonitor/Palette.cs` — utilization color thresholds.

## Build checks

Build the terminal app on any supported .NET 8 platform:

```bash
cd VramMonitor-Tui && dotnet build -c Release
```

Build the WPF app on Windows:

```powershell
cd VramMonitor
dotnet build -c Release
```

A Linux host can compile-check the Windows target with `dotnet build -c Release -p:EnableWindowsTargeting=true`; the resulting WPF app still requires Windows to run.
