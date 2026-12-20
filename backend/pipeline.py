import json
import threading
from pathlib import Path
from .vision import normalize, extract, track, control
from .actions import infer


def analyze(folder: Path, progress, stop: threading.Event):
    def update(n):
        if stop.is_set():
            raise InterruptedError
        progress(n)
    update(1)
    normalize(folder/'upload',folder/'film.mp4')
    update(5)
    frames = extract(folder/'film.mp4',update)
    update(94)
    track(frames)
    control(frames)
    events = infer(frames)
    doc = dict(frames=frames, events=events)
    (folder/'tracks.json').write_text(json.dumps(doc,allow_nan=False))
    return doc
