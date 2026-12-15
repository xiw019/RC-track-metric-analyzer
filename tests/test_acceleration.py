"""Device selection must work in CPU-only and CUDA installations without hardware in CI."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from src.core import acceleration as acc
from src.core.rf_recovery import detector


class AccelerationTests(unittest.TestCase):
    def setUp(self):
        acc._cached_probe.cache_clear()
        self.addCleanup(acc._cached_probe.cache_clear)

        def mock(target, name, value=None):
            obj = patch.object(target, name, return_value=value)
            self.addCleanup(obj.stop)
            return obj.start()

        self.torch_ready = mock(detector, "torch_available", True)
        self.onnx_ready = mock(detector, "onnx_available", True)
        self.card = mock(acc, "_nvidia_card", ("NVIDIA RTX", 16384))
        self.display = mock(acc, "_display_adapter")
        self.status = mock(acc, "_torch_status",
                           dict(cuda_available=True, gpu_name="CUDA card", memory_mib=12288))

    def test_concurrent_first_requests_share_one_successful_probe(self):
        with ThreadPoolExecutor(max_workers=4) as executor:
            infos = list(executor.map(lambda _: acc.probe_device(), range(10)))
        self.status.assert_called_once()
        self.card.assert_not_called()
        self.assertTrue(all(info["cuda_available"] for info in infos))
        self.assertEqual(infos[0]["gpu_name"], "CUDA card")
        self.assertEqual(infos[0]["memory_mib"], 12288)
        infos[0]["recommended"] = "cpu"  # callers cannot corrupt the cached recommendation
        self.assertEqual(acc.resolve_device(), "cuda")
        self.assertEqual(acc.resolve_device("cuda"), "cuda")
        self.assertEqual(acc.resolve_device("cpu"), "cpu")

    def test_cpu_selection_and_invalid_options_skip_probe(self):
        self.assertEqual(acc.resolve_device("cpu"), "cpu")
        with self.assertRaises(ValueError):
            acc.resolve_device("gpu")
        self.status.assert_not_called()

    def test_onnx_only_detects_hardware_and_suggests_gpu_pack_without_enabling_cuda(self):
        self.torch_ready.return_value = False
        info = acc.probe_device()
        self.assertTrue(info["rf_detr"])
        self.assertFalse(info["cuda_available"])
        self.assertEqual(info["gpu_name"], "NVIDIA RTX")
        self.assertEqual(info["memory_mib"], 16384)
        self.assertIn("AI pack", info["reason"])
        self.assertEqual(acc.resolve_device("cuda"), "cpu")
        self.status.assert_not_called()

    def test_non_nvidia_adapter_with_onnx(self):
        self.torch_ready.return_value = False
        self.card.return_value = None
        self.display.return_value = "AMD Radeon"
        info = acc.probe_device()
        self.assertEqual(info["gpu_name"], "AMD Radeon")
        self.assertIsNone(info["memory_mib"])
        self.assertEqual(info["recommended"], "cpu")
        self.assertTrue(info["rf_detr"])
        self.assertIn("requires NVIDIA", info["reason"])

    def test_missing_models_disable_ai(self):
        self.torch_ready.return_value = self.onnx_ready.return_value = False
        self.assertFalse(acc.probe_device()["rf_detr"])
        self.assertEqual(acc.resolve_device("cuda"), "cpu")

    def test_cuda_tensor_test_failure_preserves_torch_cpu(self):
        self.status.return_value = {"cuda_available": False, "failed": True}
        self.onnx_ready.return_value = False
        info = acc.probe_device()
        self.assertTrue(info["rf_detr"])
        self.assertIn("test failed", info["reason"])
        self.assertEqual(info["recommended"], "cpu")

    def test_timeout_or_broken_pack_preserves_onnx_only_if_available(self):
        for error in (subprocess.TimeoutExpired("torch", 25), subprocess.CalledProcessError(1, "torch")):
            for onnx in (False, True):
                with self.subTest(error=type(error), onnx=onnx):
                    acc._cached_probe.cache_clear()
                    self.status.side_effect = error
                    self.onnx_ready.return_value = onnx
                    info = acc.probe_device()
                    self.assertEqual(info["rf_detr"], onnx)
                    self.assertEqual(info["recommended"], "cpu")
                    self.assertFalse(info["cuda_available"])


class ProbeTests(unittest.TestCase):
    def test_requires_verified_cuda_result(self):
        torch = MagicMock()
        torch.cuda.get_device_properties.return_value = SimpleNamespace(name="test", total_memory=2**30)
        result = torch.ones.return_value.__matmul__.return_value.sum.return_value.item
        result.return_value = 0
        with self.assertRaises(RuntimeError):
            acc._test_cuda(torch)
        result.return_value = 64
        self.assertEqual(acc._test_cuda(torch), dict(cuda_available=True, gpu_name="test", memory_mib=1024))
        torch.ones.assert_called_with((4, 4), device="cuda")
        torch.cuda.is_available.return_value = False
        self.assertFalse(acc._test_cuda(torch)["cuda_available"])

    @patch("src.core.acceleration.subprocess.run")
    def test_probe_uses_isolated_python_with_explicit_import_paths(self, run):
        run.return_value.stdout = '{"cuda_available": false}\n'
        with patch.object(sys, "path", [str(Path.cwd() / "ai")]):
            self.assertFalse(acc._torch_status()["cuda_available"])
            self.assertEqual(json.loads(run.call_args.kwargs["input"]), sys.path)
        self.assertIn("-I", run.call_args.args[0])
        self.assertEqual(run.call_args.kwargs["creationflags"], acc._HIDDEN)
        self.assertLessEqual(run.call_args.kwargs["timeout"], 30)

    @patch("src.core.acceleration.subprocess.run")
    def test_incomplete_child_data_cannot_enable_gpu(self, run):
        for response in ("[]", "{}", '{"cuda_available": true}', "invalid"):
            run.return_value.stdout = response
            with self.assertRaises(ValueError):
                acc._torch_status()

    @patch("src.core.acceleration.subprocess.run")
    @patch("src.core.acceleration.Path.is_file", return_value=True)
    def test_nvidia_smi_parse_and_bounded_failure(self, exists, run):
        run.return_value.stdout = "NVIDIA GeForce RTX 5090, 32607\nSecond GPU, 1234\n"
        self.assertEqual(acc._nvidia_card(), ("NVIDIA GeForce RTX 5090", 32607))
        self.assertLessEqual(run.call_args.kwargs["timeout"], 3)
        self.assertEqual(run.call_args.kwargs["creationflags"], acc._HIDDEN)
        run.side_effect = subprocess.TimeoutExpired("nvidia-smi", 3)
        self.assertIsNone(acc._nvidia_card())
