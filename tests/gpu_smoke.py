"""Run explicitly with pytest -s tests/gpu_smoke.py after fetching models and sample."""
import json
from collections import Counter
from pathlib import Path

import cv2
import pytest

from backend import court, detector


@pytest.mark.parametrize("name", ["players", "court"])
def test_model_executes_on_cuda(name, monkeypatch, tmp_path):
    monkeypatch.setenv("CLIPBOARD_DEVICE", "cuda")
    options = detector.ort.SessionOptions()
    options.enable_profiling = True
    options.profile_file_prefix = str(tmp_path / name)
    monkeypatch.setattr(detector.ort, "SessionOptions", lambda: options)

    video = cv2.VideoCapture(str(detector.ROOT / "data/test.mp4"))
    try:
        ok, frame = video.read()
        assert ok, "Run python -m tools.fetch models sample first"
    finally:
        video.release()
    net = detector.session(str(detector.MODELS / f"{name}.onnx"))
    try:
        if name == "players":
            detector.detect(net, frame)
        else:
            court.landmarks(net, frame)
    finally:
        profile = Path(net.end_profiling())

    nodes = [event["args"] for event in json.loads(profile.read_text(encoding="utf-8"))
             if event["cat"] == "Node" and "provider" in event["args"]]
    print(name, Counter(node["provider"] for node in nodes))
    assert any(node["provider"] == detector.CUDA and node["op_name"] in {"Conv", "MatMul", "Gemm"}
               for node in nodes)
