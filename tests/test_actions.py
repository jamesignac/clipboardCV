import pytest

from backend.actions import infer


def sequence(handlers, gap=12):
    return [dict(t=i/8, shot=0, handler=h, players=[
        dict(id=1, xy=[25,25], team=0), dict(id=2, xy=[25-gap,25], team=0),
        dict(id=3, xy=[23,26], team=1)]) for i,h in enumerate(handlers)]


@pytest.mark.parametrize("gap, kind", [(3, "handoff"), (7, "handoff"), (7.1, "pass"), (12, "pass")])
def test_transfer_needs_evidence_on_both_ends(gap, kind):
    frames = sequence([1,1,None,2,2], gap)
    assert [e['kind'] for e in infer(frames)] == [kind]
    frames[4]['inferred'] = True
    assert infer(frames) == []
    frames[4]['inferred'] = False
    for f in frames[3:]:
        f['shot'] = 1
    assert infer(frames) == []


def test_no_positions_means_no_action():
    frames = sequence([1,1,None,2,2,2,2,2])
    for f in frames:
        for p in f['players']:
            p['xy'] = None
    assert infer(frames) == []


@pytest.mark.parametrize("handler,kind", [(2, "drive"), (1, "cut")])
def test_rim_movement(handler, kind):
    frames = sequence([handler]*7)
    for i,f in enumerate(frames):
        f['players'][1]['xy'] = [26-2*i,25]
    assert kind in [e['kind'] for e in infer(frames, basket='left')]
    assert kind not in [e['kind'] for e in infer(frames, basket='right')]


def test_screen_needs_a_close_defender():
    frames = sequence([2]*7)
    for i,f in enumerate(frames):
        f['players'][1]['xy'] = [24,19+2*i]
    assert [e['kind'] for e in infer(frames)] == ['screen']
    frames[3]['players'][2]['xy'] = [40,40]
    assert infer(frames) == []


def test_evaluation_requires_one_to_one_matches_and_tracks_actor_errors():
    from tools.evaluate import score
    event = dict(kind='pass', start=1., actors=[1,2], chance='a')
    result = score([event, event, dict(event, chance='b')], [dict(event, actors=[2,1])])
    assert result['pass']['matched'] == 1
    assert result['pass']['with_actors'] == 0
    assert result['pass']['precision'] == .333
