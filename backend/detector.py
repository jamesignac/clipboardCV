from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"


def session(model):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.log_severity_level = 3
    return ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])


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
    for kind, labels, threshold in [('player', [4, 5, 6, 7, 8], .32), ('ball', [1], .18)]:
        scores = 1 / (1 + np.exp(-logits[0][:, labels].max(1)))
        chosen = []
        for idx in np.argsort(-scores):
            if scores[idx] < threshold:
                break
            if chosen and overlap(boxes[[idx]], boxes[chosen]).max() > .60:
                continue
            chosen.append(idx)
            candidates.append((kind, boxes[idx], float(scores[idx])))
    return candidates
