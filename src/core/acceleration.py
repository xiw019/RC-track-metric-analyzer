"""Select the RF-DETR inference device without initializing CUDA or Core ML in Studio.

The API keeps the device name "cuda" for "the tested GPU". On a Mac that GPU is
reached through Core ML, and accelerator says which one applies.
"""
from __future__ import annotations

from functools import lru_cache
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Lock

_PROBE_LOCK = Lock()
_HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _nvidia_card() -> tuple[str, int | None] | None:
    """Report hardware even in the lightweight build. This never enables CUDA."""
    executable = "nvidia-smi"
    if sys.platform == "win32":
        paths = (
            Path(os.environ.get("WINDIR", r"C:\Windows")) / "System32/nvidia-smi.exe",
            Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "NVIDIA Corporation/NVSMI/nvidia-smi.exe",
        )
        executable = next((str(p) for p in paths if p.is_file()), "")
        if not executable:
            return None
    try:
        query = subprocess.run(
            [executable, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            timeout=3, creationflags=_HIDDEN, check=True, capture_output=True,
            encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    for line in query.stdout.splitlines():
        name, separator, memory = line.rpartition(",")
        if separator and name.strip():
            size = memory.strip()
            return name.strip(), int(size) if size.isdigit() else None
    return None


def _display_adapter() -> str | None:
    """Display the Windows adapter or Apple chip when the NVIDIA tools are absent."""
    if sys.platform == "darwin":
        try:
            return subprocess.run(
                ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], timeout=3, check=True,
                capture_output=True, encoding="utf-8", stdin=subprocess.DEVNULL,
            ).stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            return None
    if sys.platform != "win32":
        return None
    import ctypes as ct
    from ctypes.wintypes import DWORD, WCHAR

    class DisplayDevice(ct.Structure):
        _fields_ = [
            ("cb", DWORD), ("device", WCHAR * 32), ("name", WCHAR * 128),
            ("flags", DWORD), ("id", WCHAR * 128), ("key", WCHAR * 128),
        ]

    try:
        enum = ct.windll.user32.EnumDisplayDevicesW
        for index in range(32):
            d = DisplayDevice()
            d.cb = ct.sizeof(d)
            if not enum(None, index, ct.byref(d), 0):
                break
            if d.flags & 1 and d.name and not d.flags & 8:  # Attached, non-mirroring
                return d.name
    except (AttributeError, OSError):
        pass
    return None


def _test_cuda(torch) -> dict:
    # A driver or torch.cuda.is_available alone does not prove that the
    # installed kernels can run on this GPU. item() synchronizes the result.
    if not torch.cuda.is_available():
        return {"cuda_available": False}
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    values = torch.ones((4, 4), device="cuda")
    if (values @ values).sum().item() != 64:
        raise RuntimeError("Incorrect CUDA check result.")
    return {"cuda_available": True, "gpu_name": props.name,
            "memory_mib": int(props.total_memory // (1024 * 1024))}


def _child() -> None:
    # -I and python311._pth exclude the optional sibling ai/ directory.
    # Inherit exactly the server's import roots, including the staged AI pack.
    sys.path[:] = json.load(sys.stdin)
    if sys.argv[1:] == ["coreml"]:
        from src.core.rf_recovery import ort_detector
        try:
            result = ort_detector.verify_coreml()
        except Exception:
            result = {"matches": False, "failed": True}
        print(json.dumps(result))
        return
    import torch
    try:
        result = _test_cuda(torch)
    except Exception:
        result = {"cuda_available": False, "failed": True}
    print(json.dumps(result))


def _probe(*args, timeout) -> dict:
    child = subprocess.run(
        [sys.executable, "-I", "-B", "-X", "utf8", str(Path(__file__).resolve()), *args],
        input=json.dumps([os.fspath(p) for p in sys.path if isinstance(p, (str, Path))]),
        timeout=timeout, capture_output=True, check=True, encoding="utf-8",
        errors="replace", creationflags=_HIDDEN,
    )
    return json.loads(child.stdout.strip().splitlines()[-1])


def _coreml_status() -> dict:
    """Compile, compare and time Core ML in a child. The first compile takes about 25 s."""
    result = _probe("coreml", timeout=180)
    if not isinstance(result, dict) or not isinstance(result.get("matches"), bool):
        raise ValueError("The Core ML probe returned an invalid result.")
    if result["matches"] and not all(
            isinstance(result.get(k), (int, float)) and result[k] > 0 for k in ("cpu_ms", "coreml_ms")):
        raise ValueError("The Core ML probe returned incomplete timing.")
    return result


def _torch_status() -> dict:
    """A broken driver or native DLL must not crash or hang the host process."""
    result = _probe(timeout=25)
    if not isinstance(result, dict) or not isinstance(result.get("cuda_available"), bool):
        raise ValueError("The device probe returned an invalid result.")
    if result["cuda_available"] and not (
        isinstance(result.get("gpu_name"), str) and isinstance(result.get("memory_mib"), int)
    ):
        raise ValueError("The device probe returned incomplete GPU details.")
    return result


@lru_cache(maxsize=1)
def _cached_probe() -> dict:
    from .rf_recovery import detector

    torch_ready = detector.torch_available()
    onnx_ready = detector.onnx_available()
    status = {}
    problem = None
    if torch_ready:
        try:
            status = _torch_status()
        except subprocess.TimeoutExpired:
            problem = "The CUDA check timed out."
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            problem = "The AI pack could not start."
    coreml = {}
    if not torch_ready and sys.platform == "darwin" and detector.coreml_supported():
        try:
            coreml = _coreml_status()
        except subprocess.TimeoutExpired:
            coreml = {"problem": "The Apple GPU check timed out."}
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            coreml = {"problem": "The Apple GPU check could not run."}
    ready = onnx_ready or (torch_ready and not problem)

    # Require a clear gain. A slower or different result keeps the CPU.
    apple = bool(coreml.get("matches")) and coreml["coreml_ms"] < .8 * coreml["cpu_ms"]
    cuda = status.get("cuda_available", False) or apple
    nvidia = None
    if cuda and not apple:
        name, memory = status["gpu_name"], status["memory_mib"]
    else:
        nvidia = _nvidia_card()
        name, memory = nvidia or (_display_adapter(), None)

    if problem:
        reason = problem + (" RF-DETR will use the CPU." if ready else " RF-DETR is unavailable.")
    elif not ready:
        reason = "RF-DETR is unavailable. The CPU tracker is ready."
    elif apple:
        speed = coreml["cpu_ms"] / coreml["coreml_ms"]
        reason = f"Apple GPU acceleration recommended for RF-DETR. It was {speed:.1f}× faster than the CPU in a test."
    elif cuda:
        reason = "GPU acceleration recommended for RF-DETR."
    elif coreml.get("problem"):
        reason = coreml["problem"] + " RF-DETR will use the CPU."
    elif coreml.get("failed") or coreml and not coreml.get("matches"):
        reason = "The Apple GPU did not reproduce the CPU result. RF-DETR will use the CPU."
    elif coreml:
        reason = "The Apple GPU was not faster in a test. RF-DETR will use the CPU."
    elif sys.platform == "darwin" and not nvidia:
        reason = "RF-DETR runs on this Mac's CPU."
    elif not torch_ready and (nvidia or "nvidia" in (name or "").lower()):
        reason = "RF-DETR runs on CPU. Install the AI pack for NVIDIA GPU acceleration."
    elif not torch_ready:
        reason = "RF-DETR runs on CPU. GPU acceleration requires NVIDIA CUDA and the AI pack."
    elif status.get("failed"):
        reason = "The GPU test failed. RF-DETR will use the CPU."
    else:
        reason = "CUDA is unavailable. RF-DETR will use the CPU."

    return dict(gpu_name=name, memory_mib=memory, cuda_available=cuda, rf_detr=ready,
                recommended="cuda" if cuda and ready else "cpu", reason=reason,
                accelerator="coreml" if apple else "cuda" if cuda else None)


def probe_device() -> dict:
    """Probe once per server session, including simultaneous first requests."""
    with _PROBE_LOCK:
        return _cached_probe().copy()


def resolve_device(preference: str = "auto") -> str:
    """Only RF-DETR uses this device. CPU mode never initializes CUDA here."""
    if preference == "cpu":
        return "cpu"
    if preference not in ("auto", "cuda"):
        raise ValueError("Choose auto, cuda or cpu.")
    return probe_device()["recommended"]


if __name__ == "__main__":
    _child()
