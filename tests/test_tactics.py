import pytest

from backend.actions import infer
from test_actions import sequence


def test_game_splits_are_independent():
    from tools.fetch import TRAIN, VALIDATION, TEST
    assert len(set(TRAIN + VALIDATION + TEST)) == 10
    assert "114169" in TEST


def test_drive_starts_near_perimeter_and_is_counted_once():
    frames = sequence([2]*24)
    for i, f in enumerate(frames):
        f['players'][1]['xy'] = [34-max(0,i-3)*1.15, 25]
    drives = [e for e in infer(frames) if e["kind"] == "drive"]
    assert len(drives) == 1
    assert drives[0]["actors"] == [2]
    assert drives[0]["start"] <= .875


def test_do_not_classify_a_fast_run_with_no_direct_ball_evidence():
    frames = sequence([2]*18)
    for i, f in enumerate(frames):
        f["inferred"] = True
        f['players'][1]['xy'] = [34-i*1.3, 25]
    assert not any(e["kind"] == "drive" for e in infer(frames))


def test_aggregate_uses_event_counts_instead_of_game_averages():
    from tools.evaluate import aggregate, score
    e = dict(kind='drive', chance='x', start=1, actors=[1])
    results = aggregate([score([e], [e]), score([], [e]*3)])
    assert results['drive']['recall'] == .25
    assert results['drive']['f1'] == pytest.approx(.4)
    assert results['drive']['with_actors'] == 1
    assert results['screen']['f1'] == 0


def test_drive_never_bridges_a_cut_or_tracking_jump():
    frames = sequence([2]*10)
    for i,f in enumerate(frames):
        f["players"][1]["xy"] = [32-.5*i-(14 if i>=5 else 0),25]
    assert not any(e['kind']=='drive' for e in infer(frames))
    for i,f in enumerate(frames):
        f["players"][1]["xy"] = [30-2*i,25]
        f["shot"] = int(i>=5)
    assert not any(e['kind']=='drive' for e in infer(frames))


def test_screen_suppression_keeps_distinct_pairs_and_later_crossings():
    from backend.tactics import Candidate, peaks
    frames = sequence([2]*28)
    def crossing(i, pair):
        return Candidate('screen',pair,i,i+3,{})
    rows = [(1.,crossing(4,(1,2))), (2.,crossing(5,(2,1))),
            (1.,crossing(5,(3,4))), (1.,crossing(22,(1,2)))]
    assert [c.actors for c in peaks(rows, frames, 0)] == [(2,1),(3,4),(1,2)]


def test_screen_requires_control_by_the_attacking_team():
    frames = sequence([3]*7)
    for i,f in enumerate(frames):
        f['players'][1]['xy'] = [24,19+2*i]
    assert infer(frames, offense=0) == []


def test_training_label_requires_same_kind_roles_and_nearby_onset():
    from backend.tactics import Candidate
    from tools.train_tactics import positive
    frames = sequence([2]*10)
    c = Candidate('screen', (1,2), 4, 7, {})
    event = dict(kind='screen', actors=[1,2], start=.25)
    assert positive(c, frames, [event])
    for change in [dict(actors=[2,1]),dict(kind='pass'),dict(start=.125)]:
        assert not positive(c, frames, [dict(event, **change)])
