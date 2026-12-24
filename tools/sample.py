"""Build the optional local replay from the public sample. No uploads are reused."""
import threading

from backend.detector import ROOT
from backend.pipeline import analyze
from tools.sample_check import measure


if __name__ == "__main__":
    sample = ROOT / "data" / "test.mp4"
    if not sample.is_file():
        raise SystemExit("Run python -m tools.fetch models sample first.")
    folder = ROOT / "data" / "sample"
    folder.mkdir(exist_ok=True)
    doc = analyze(folder, lambda _: None, threading.Event(), source=sample)
    measure(doc["frames"])
    for event in doc["events"]:
        print(event["start"], event["kind"], event["actors"])
