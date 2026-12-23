import hashlib
import json
import threading
from pathlib import Path
from .vision import normalize, extract, track, control
from .actions import infer
from .continuity import project_missing


def analyze(folder: Path, progress, stop: threading.Event, *, source=None):
    def update(n):
        if stop.is_set():
            raise InterruptedError
        progress(n)
    update(1)
    normalize(source or folder/'upload',folder/'film.mp4')
    update(5)
    frames = extract(folder/'film.mp4',update)
    update(94)
    track(frames)
    control(frames)
    events = infer(frames)
    project_missing(frames)
    # Different clips can have identical predictions, especially empty frames.
    with (folder/'film.mp4').open('rb') as film:
        digest = hashlib.file_digest(film, 'sha256').hexdigest()
    doc = dict(film_sha256=digest, frames=frames, events=events)
    (folder/'tracks.json').write_text(json.dumps(doc,allow_nan=False))
    return doc
