"""Opt-in regression check. Run tools.fetch tactics first. No training here."""
import json

from backend.tactics import MODEL
from tools.evaluate import aggregate, evaluate
from tools.fetch import TEST, TRAIN, VALIDATION


def test_held_out_actions():
    metadata = json.loads(MODEL.read_text())
    assert tuple(metadata["train"]) == TRAIN
    assert tuple(metadata["validation"]) == VALIDATION
    reports = [evaluate(game) for game in TEST]
    assert all(r["sampled_chances"] == r["usable_chances"] for r in reports)
    assert sum(r["usable_chances"] for r in reports) == 756
    results = aggregate([r["events"] for r in reports])
    print(json.dumps(results, indent=2))
    # Original baee481 counts (labels, predictions, matched with correct actors).
    # Compare at the same half-second onset tolerance on the same four games.
    for kind, (labels, predictions, correct) in {
        "drive": (242, 275, 67),
        "screen": (1034, 715, 376),
        "handoff": (138, 80, 45),
    }.items():
        r = results[kind]
        assert r["labels"] == labels
        assert r["with_actors"] * (labels+predictions) > correct * (labels+r["predictions"])
    # Passes and handoffs partition the same detected exchange candidates.
    assert results["pass"]["labels"] == 1568
    assert results["pass"]["predictions"] + results["handoff"]["predictions"] == 1405
