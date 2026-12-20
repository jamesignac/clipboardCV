"""Optimize the existing RF-DETR classification weights on matched query embeddings."""
import json
from collections import defaultdict

import cv2
import numpy as np
import onnx
from onnx import helper, numpy_helper
from scipy.optimize import linear_sum_assignment, minimize
from scipy.special import expit

from backend.detector import MODELS, session, tensor, corners, overlap
from tools.fetch import DATA, selected

LABELS = [1, 4, 9]
FEATURE = "/transformer/decoder/norm/LayerNormalization_output_0"


def samples(model):
    coco = json.loads((DATA / 'train.json').read_text())
    annotations = defaultdict(list)
    for a in coco['annotations']:
        c = a['category_id']
        if c in (1, 10) or 3 <= c <= 9:
            annotations[a['image_id']].append((a['bbox'], 0 if c == 1 else 2 if c == 10 else 1))
    model.graph.output.append(helper.make_tensor_value_info(FEATURE, onnx.TensorProto.FLOAT, [1, 300, 256]))
    net = session(model.SerializeToString())
    del model.graph.output[-1]
    result = []
    for n, im in enumerate(selected(coco)):
        frame = cv2.imread(str(DATA / "images" / f"{im['id']}.jpg"))
        if frame is None:
            raise ValueError("Run python -m tools.fetch images before training")
        boxes, scores, features = net.run(None, {'input': tensor(frame)})
        truth, cats = zip(*annotations[im['id']])
        truth = np.array(truth, dtype=float)
        truth[:, 2:] += truth[:, :2]
        truth /= [im['width'], im['height']] * 2
        iou = overlap(corners(boxes[0]), truth)
        targets = np.zeros((300, 3))
        rows, cols = linear_sum_assignment(-iou)
        for i, j in zip(rows, cols):
            if iou[i, j] >= .5:
                targets[i, cats[j]] = 1
        keep = (targets.max(1) > 0) | (scores[0][:, LABELS].max(1) > -5)
        result.append((features[0][keep], targets[keep], np.bincount(cats, minlength=3)))
        if n % 20 == 0:
            print(n, flush=True)
    return result


def train():
    model = onnx.load(MODELS / "players.onnx")
    params = {a.name: a for a in model.graph.initializer}
    weights, bias = params['onnx::MatMul_4601'], params['class_embed.bias']
    w, b = (numpy_helper.to_array(a).copy() for a in (weights, bias))
    initial = np.vstack([w[:, LABELS], b[LABELS]]).astype(float)
    data = samples(model)
    def split(group):
        features, targets, counts = zip(*group)
        x = np.vstack(features)
        return np.column_stack([x, np.ones(len(x))]), np.vstack(targets), np.sum(counts, 0)
    x, y, _ = split(data[:160])
    def loss(flat):
        theta = flat.reshape(initial.shape)
        d = theta - initial
        z = x @ theta
        return (np.logaddexp(0, z) - y*z).sum() + 150*(d*d).sum(), (x.T @ (expit(z)-y) + 300*d).ravel()
    fitted = minimize(loss, initial.ravel(), jac=True, method='L-BFGS-B',
                      options={'maxiter': 80}).x.reshape(initial.shape)
    xx, yy, totals = split(data[160:])
    for name, theta in [('original', initial), ('adapted', fitted)]:
        pred = expit(xx @ theta) >= [.18, .32, .5]
        tp = (yy * pred).sum(0)
        print(name, 'ball/player/official', 'matched', tp, 'positive queries', pred.sum(0), 'targets', totals)
    w[:, LABELS], b[LABELS] = fitted[:-1], fitted[-1]
    for dest, array in [(weights, w), (bias, b)]:
        dest.CopyFrom(numpy_helper.from_array(array, dest.name))
    onnx.save(model, MODELS / "adapted.onnx")
    np.savez(DATA / "classifier.npz", weights=fitted)


if __name__ == "__main__":
    train()
