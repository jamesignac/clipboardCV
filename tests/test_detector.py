from unittest.mock import Mock

import pytest

from backend import detector

CPU = "CPUExecutionProvider"
CUDA = "CUDAExecutionProvider"


@pytest.fixture
def runtime(monkeypatch):
    fake = Mock()
    fake.get_available_providers.return_value = [CUDA, CPU]
    fake.InferenceSession.return_value.get_providers.return_value = [CUDA, CPU]
    monkeypatch.setattr(detector, "ort", fake)
    monkeypatch.setattr(detector, "distribution", Mock(side_effect=detector.PackageNotFoundError))
    monkeypatch.delenv("CLIPBOARD_DEVICE", raising=False)
    return fake


def test_prefers_cuda_with_cpu_for_unsupported_operations(runtime):
    detector.session("players.onnx")
    assert runtime.InferenceSession.call_args.kwargs["providers"] == [(CUDA, {"use_tf32": 0}), CPU]
    runtime.preload_dlls.assert_called_once()


def test_cpu_install_needs_no_cuda_libraries(runtime):
    runtime.get_available_providers.return_value = [CPU]
    detector.session("court.onnx")
    assert runtime.InferenceSession.call_args.kwargs["providers"] == [CPU]
    runtime.preload_dlls.assert_not_called()


def test_cpu_override_skips_cuda(runtime, monkeypatch):
    monkeypatch.setenv("CLIPBOARD_DEVICE", "cpu")
    detector.session("court.onnx")
    assert runtime.InferenceSession.call_args.kwargs["providers"] == [CPU]
    runtime.preload_dlls.assert_not_called()


def test_auto_warns_when_cuda_initialization_falls_back(runtime, caplog):
    runtime.InferenceSession.return_value.get_providers.return_value = [CPU]
    detector.session("players.onnx")
    assert "CPU" in caplog.text


def test_auto_falls_back_when_cuda_library_cannot_load(runtime, caplog):
    runtime.preload_dlls.side_effect = OSError("Missing library")
    detector.session("court.onnx")
    assert runtime.InferenceSession.call_args.kwargs["providers"] == [CPU]
    assert "CPU" in caplog.text


def test_required_cuda_reports_library_failure(runtime, monkeypatch):
    monkeypatch.setenv("CLIPBOARD_DEVICE", "cuda")
    runtime.preload_dlls.side_effect = OSError("Missing library")
    with pytest.raises(RuntimeError, match="CUDA"):
        detector.session("court.onnx")
    runtime.InferenceSession.assert_not_called()


@pytest.mark.parametrize("available", [[CPU], [CUDA, CPU]])
def test_required_cuda_rejects_cpu_only_session(runtime, monkeypatch, available):
    monkeypatch.setenv("CLIPBOARD_DEVICE", "cuda")
    runtime.get_available_providers.return_value = available
    runtime.InferenceSession.return_value.get_providers.return_value = [CPU]
    with pytest.raises(RuntimeError, match="CUDA"):
        detector.session("court.onnx")


def test_required_cuda_disables_runtime_retry_on_cpu(runtime, monkeypatch):
    monkeypatch.setenv("CLIPBOARD_DEVICE", "cuda")
    detector.session("players.onnx").disable_fallback.assert_called_once()


def test_invalid_device_is_reported(runtime, monkeypatch):
    monkeypatch.setenv("CLIPBOARD_DEVICE", "cdua")
    with pytest.raises(ValueError, match="CLIPBOARD_DEVICE"):
        detector.session("players.onnx")
