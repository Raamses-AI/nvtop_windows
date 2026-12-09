"""Shared fixtures: captured nvidia-smi output and LLM command lines.

No GPU is needed to run the suite; the CSV below is transcribed from the real
output of the Asus-AI box (three GPUs, one of them in an OCuLink dock).
"""

import sys

GPU_UUID_3060 = "GPU-11111111-1111-1111-1111-111111111111"
GPU_UUID_2070 = "GPU-bd790b3f-8141-920b-b3f8-f9cc6145ee4a"
GPU_UUID_5070 = "GPU-33333333-3333-3333-3333-333333333333"

GPU_CSV = "\r\n".join([
    "0, %s, GeForce RTX 3060, 11227, 12288, 1061, 71, 46, 14.40, 175.00" % GPU_UUID_3060,
    "1, %s, GeForce RTX 2070, 7003, 8192, 1189, 0, 43, 4.44, 175.00" % GPU_UUID_2070,
    "2, %s, GeForce RTX 5070, 11082, 12288, 1206, 0, 46, [Not Supported], [Not Supported]" % GPU_UUID_5070,
    "",
]) + "\r\n"

# Synthetic pids: never a live process on the box that runs the suite.
PID_ENGINE = 999999901
PID_OTHER = 999999902

PROC_CSV = "\r\n".join([
    "%d, %s, 5612, /home/sean/.local/share/strata/components/engine/0.1.69-linux-x86_64-cuda-cuda13/strata" % (PID_ENGINE, GPU_UUID_3060),
    "%d, %s, 3221, /home/sean/.local/share/strata/components/engine/0.1.69-linux-x86_64-cuda-cuda13/strata" % (PID_ENGINE, GPU_UUID_2070),
    "%d, %s, 2190, /home/sean/.local/share/strata/components/engine/0.1.69-linux-x86_64-cuda-cuda13/strata" % (PID_ENGINE, GPU_UUID_5070),
    "%d, %s, 1024, /usr/lib/pymodules/python3.12/venv/bin/python, with a comma" % (PID_OTHER, GPU_UUID_3060),
    "",
]) + "\r\n"

STRATA_CMDLINE = (
    "/home/sean/.local/share/strata/components/engine/0.1.69-linux-x86_64-cuda-cuda13/strata --serve "
    "--pack /home/sean/.local/share/strata/Strata-data/packs/coder-iq1_m "
    "--native /home/sean/.local/share/strata/Strata-data/packs/coder-iq1_m/"
    "Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf "
    "--ple-gguf /home/sean/.local/share/strata/Strata-data/packs/coder-iq1_m/"
    "Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00002-of-00002.gguf "
    "--expert-profile /home/sean/.local/share/strata/terminal/0.1.70/data/expert-profile-coder.bin "
    "--expert-cache auto --prefill auto --spec 4 --spec-min-p 0.5 "
    "--max-context 131072 --kv int8 --mmap-experts --prompt-cache-spread --layer-split auto"
)

LLAMA_CMDLINE = (
    "/home/sean/llama.cpp/build/bin/llama-server -m /models/qwen3-32b-Q4_K_M.gguf "
    "--ctx-size 32768 --n-gpu-layers 99 --tensor-split 1,1"
)

VLLM_CMDLINE = "python3 -m vllm.entrypoints.openai.api_server --model Qwen/Qwen3-32B --max-model-len 32768"

NOT_ENGINES = [
    "/usr/bin/Xorg -n 1",
    "/usr/lib/pymodules/python3.12/venv/bin/python -m http.server 8080",
    "node /srv/app/dist/server.js",
]


def fake_smi_script(dev_csv: str = GPU_CSV, proc_csv: str = PROC_CSV) -> str:
    """A stand-in nvidia-smi so the CLI can be exercised without a GPU."""
    return (
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "DEV = " + repr(dev_csv) + "\n"
        "PROC = " + repr(proc_csv) + "\n"
        "args = sys.argv[1:] if len(sys.argv) > 1 else []\n"
        "flag = args[0] if args else ''\n"
        "if flag.startswith('--query-compute-apps'):\n"
        "    sys.stdout.write(PROC)\n"
        "elif flag.startswith('--query-gpu'):\n"
        "    sys.stdout.write(DEV)\n"
        "elif flag == '--version':\n"
        "    sys.stdout.write('nvidia-smi >= 4.6.0 (driver 546.12.03)\\n')\n"
        "else:\n"
        "    sys.stdout.write(DEV)\n"
    )


def write_fake_smi(path, dev_csv: str = GPU_CSV, proc_csv: str = PROC_CSV):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(fake_smi_script(dev_csv, proc_csv))
    mode = 0o755
    try:
        import os
        os.chmod(path, mode)
    except OSError:
        pass
    return path


# ---- AMD / rocm-smi fixtures -----------------------------------------------
# Transcribed from the formats documented at rocm.docs.amd.com: sectioned
# text, every data line shaped "GPU[i] : Metric (unit): value".

AMD_CARD_SERIES = "AMD Radeon RX 7900 XTX"

AMD_DEV_OUTPUT = """\
================================================================================
=================================== GPU use ===================================
GPU[0] : GPU use (%): 87
GPU[1] : GPU use (%): 12
================================================================================
================================ Memory Usage (Bytes) ==========================
GPU[0] : VRAM Total Memory (B): 25769803776
GPU[0] : VRAM Total Used Memory (B): 22548578304
GPU[1] : VRAM Total Memory (B): 25769803776
GPU[1] : VRAM Total Used Memory (B): 1073741824
================================================================================
=============================== Temperature (Sensor) ==========================
GPU[0] : Temperature (Sensor edge) (C): 74.0
GPU[0] : Temperature (Sensor junction) (C): 81.0
GPU[0] : Temperature (Sensor memory) (C): 68.0
GPU[1] : Temperature (Sensor edge) (C): 45.0
GPU[1] : Temperature (Sensor junction) (C): 47.0
GPU[1] : Temperature (Sensor memory) (C): 44.0
================================================================================
============================= Average Graphics Package Power (W) ==============
GPU[0] : Average Graphics Package Power (W): 285.0
GPU[1] : Average Graphics Package Power (W): 11.0
================================================================================
=================================== Product Info ==============================
GPU[0] : Card Series: AMD Radeon RX 7900 XTX
GPU[1] : Card Series: AMD Radeon RX 7600
================================================================================
============================= End of ROCm SMI Log =============================
"""

AMD_PROC_OUTPUT = """\
======================= ROCm System Management Interface =======================
================================== KFD Processes ===============================
KFD process information:
PID PROCESS NAME GPU(s) VRAM USED SDMA USED CU OCCUPANCY
999999911 llama-server 0 22548578304 0 0
999999912 python 1 1073741824 0 0
============================== End of ROCm SMI Log =============================
"""

AMD_PIDGPUS_OUTPUT = """\
======================= ROCm System Management Interface =======================
================================ GPU(s) per PID ================================
PID GPU(s)
999999911 0
999999912 1
============================== End of ROCm SMI Log =============================
"""

AMD_VERSION_OUTPUT = """\
ROCM-SMI version: 2.2.0
ROCM-SMI-LIB version: 6.2.4
"""


def fake_rocm_smi_script(dev_text: str = AMD_DEV_OUTPUT,
                         proc_text: str = AMD_PROC_OUTPUT,
                         pidgpus_text: str = "",
                         version_text: str = AMD_VERSION_OUTPUT) -> str:
    """A stand-in rocm-smi so the AMD backend can be exercised without a GPU."""
    return (
        "#!" + "{python}" + "\n"
        "import sys\n"
        "DEV = " + repr(dev_text) + "\n"
        "PROC = " + repr(proc_text) + "\n"
        "PIDGPUS = " + repr(pidgpus_text) + "\n"
        "VER = " + repr(version_text) + "\n"
        "args = sys.argv[1:]\n"
        "flag = args[0] if args else ''\n"
        "if '--version' in args:\n"
        "    sys.stdout.write(VER)\n"
        "elif '--showpids' in args:\n"
        "    sys.stdout.write(PROC)\n"
        "elif '--showpidgpus' in args:\n"
        "    sys.stdout.write(PIDGPUS)\n"
        "else:\n"
        "    sys.stdout.write(DEV)\n"
    ).format(python=sys.executable)


def write_fake_rocm_smi(path, **kwargs):
    import os
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(fake_rocm_smi_script(**kwargs))
    os.chmod(path, 0o755)
    return path
