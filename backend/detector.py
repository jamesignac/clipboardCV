import logging
import os
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
CUDA = "CUDAExecutionProvider"
CPU = "CPUExecutionProvider"
logger = logging.getLogger(__name__)


def _preload_cuda():
    ort.preload_dlls(directory="")
    if os.name == "nt":
        # ORT 1.23's preload list predates the extra engine loaded by cuDNN 9.29.
        import ctypes
        try:
            cudnn = distribution("nvidia-cudnn-cu12")
        except PackageNotFoundError:
            return  # System CUDA installation.
        engine = cudnn.locate_file("nvidia/cudnn/bin/cudnn_engines_tensor_ir64_9.dll")
        if engine.is_file():
            ctypes.WinDLL(str(engine))


def session(model):
    device = os.getenv("CLIPBOARD_DEVICE", "auto").lower()
    if device not in ("auto", "cpu", "cuda"):
        raise ValueError("CLIPBOARD_DEVICE must be auto, cpu or cuda.")
    use_cuda = device != "cpu" and CUDA in ort.get_available_providers()
    if use_cuda:
        try:
            _preload_cuda()
        except (OSError, RuntimeError) as exc:
            if device == "cuda":
                raise RuntimeError("Could not load CUDA libraries.") from exc
            logger.warning("Could not load CUDA libraries. Using CPU. %s", exc)
            use_cuda = False
    elif device == "cuda":
        raise RuntimeError("CUDA provider unavailable. Install requirements-gpu.txt.")

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.log_severity_level = 3
    # TF32 rounding changed handler assignments and a handoff on the sample.
    providers = [(CUDA, {"use_tf32": 0}), CPU] if use_cuda else [CPU]
    net = ort.InferenceSession(model, options, providers=providers)
    if use_cuda and CUDA not in net.get_providers():
        if device == "cuda":
            raise RuntimeError("CUDA initialization failed. Check the driver and CUDA dependencies.")
        logger.warning("CUDA initialization failed. Running inference on CPU.")
    if device == "cuda":
        # Unsupported nodes may use CPU, but never retry the entire graph there.
        net.disable_fallback()
    return net


def tensor(image, size=640):
    rgb = cv2.resize(image, (size, size))[:, :, ::-1].astype(np.float32) / 255
    rgb -= np.array([.485, .456, .406], np.float32)
    rgb /= np.array([.229, .224, .225], np.float32)
    return rgb.transpose(2, 0, 1)[None]


def corners(boxes):
    center, half = boxes[:, :2], boxes[:, 2:] / 2
    return np.column_stack((center - half, center + half)).clip(0, 1)


def overlap(a, b):
    size = np.minimum(a[:, None, 2:], b[:, 2:]) - np.maximum(a[:, None, :2], b[:, :2])
    area = size.clip(0).prod(2)
    return area / ((a[:, 2:] - a[:, :2]).prod(1)[:, None] +
                   (b[:, 2:] - b[:, :2]).prod(1) - area + 1e-8)


def detect(net, frame):
    boxes, logits = net.run(None, {"input": tensor(frame)})
    boxes = corners(boxes[0])
    candidates = []
    for kind, labels, threshold in [('player', [4, 5, 6, 7, 8], .18), ('ball', [1], .18),
                                    ('rim', [10], .45)]:
        scores = 1 / (1 + np.exp(-logits[0][:, labels].max(1)))
        chosen = []
        for idx in np.argsort(-scores):
            if scores[idx] < threshold:
                break
            if kind == 'player' and logits[0, idx, 9] > logits[0, idx, labels].max():
                continue
            if chosen and overlap(boxes[[idx]], boxes[chosen]).max() > .60:
                continue
            chosen.append(idx)
            candidates.append((kind, boxes[idx], float(scores[idx])))
    return candidates
