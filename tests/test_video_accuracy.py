from math import dist
from unittest.mock import Mock

import numpy as np
import pytest

from backend import vision, court


def test_rim_uses_existing_detector_pass_and_never_becomes_a_player(monkeypatch):
    cap = Mock()
    cap.get.return_value = 1
    cap.grab.return_value = True
    cap.retrieve.return_value = (True,np.zeros((360,640,3),np.uint8))
    monkeypatch.setattr(vision.cv2,"VideoCapture",lambda _:cap)
    monkeypatch.setattr(court,"landmarks",lambda *_:None)
    net = Mock()
    boxes = np.array([[[.3,.4,.08,.05],[.3,.4,.04,.07]]])
    logits = np.full((1,2,11),-10.)
    logits[0,0,10] = logits[0,1,1] = 10.
    net.run.return_value = (boxes,logits)
    monkeypatch.setattr(vision,"network",lambda _:net)
    frame, = vision.extract("test",lambda _:None)
    net.run.assert_called_once()
    assert not frame['players'] and len(frame['balls']) == 1
    assert frame['rim_ball'] == [0,0,1]


def test_arc_corners_lie_on_both_three_point_arcs():
    for index, basket in [(7, 5.25), (8, 5.25), (24, 88.75), (25, 88.75)]:
        assert dist(court.POINTS[index], [basket,25]) == pytest.approx(23.75, abs=.001)


def test_translation_of_the_same_scene_does_not_start_a_new_shot():
    gray = np.random.default_rng(0).integers(0, 190, (360,640), dtype=np.uint8)
    assert not vision.scene_change(gray,np.roll(gray, 60, axis=1))
    assert vision.scene_change(gray,np.full_like(gray,235))


def test_crop_recovery_converts_coordinates_and_skips_strong_or_cpu(monkeypatch):
    image = np.zeros((720,1280,3),np.uint8)
    net = Mock()
    net.get_providers.return_value = ['CPUExecutionProvider']
    detect = Mock(side_effect=[[], [('ball', [.45,.25,.55,.35], .85)]])
    monkeypatch.setattr(vision, 'detect', detect)
    assert vision.recover_ball(net, image, []) == []
    net.get_providers.return_value = ['CUDAExecutionProvider']
    confident = [[.4,.3,.8]]
    assert vision.recover_ball(net, image, confident) == confident
    detect.assert_not_called()
    result = vision.recover_ball(net, image, [])
    assert result[0] == pytest.approx([920/1280, .30, .85])
    assert detect.call_count == 2


def test_opposing_possession_needs_sustained_direct_evidence():
    from backend.possession import assign
    frames = [dict(shot=0, t=i/8, players=[dict(id=1,team=0),dict(id=2,team=1)], handler=h)
              for i,h in enumerate([1,1,1,1,2,2,1,1,1,None,2,2,2,2,2])]
    assign(frames)
    assert [f['offense'] for f in frames] == [0]*10 + [1]*5
    for f in frames[10:]:
        f['inferred'] = True
    assign(frames)
    assert all(f['offense']==0 for f in frames)
    frames[-1].update(shot=1,handler=None)
    assign(frames)
    assert frames[-1]['offense'] is None


def test_passes_for_both_teams_and_manual_override():
    from backend.actions import infer
    players = [dict(id=i, team=i//3, xy=[10*i,25]) for i in range(1,5)]
    frames = [dict(t=i/8, shot=0, players=players, handler=h)
              for i,h in enumerate([1]*4+[2]*4+[3]*4+[4]*4)]
    assert [e["actors"] for e in infer(frames) if e["kind"]=="pass"] == [[1,2],[3,4]]
    assert [e["actors"] for e in infer(frames, offense=1) if e["kind"]=="pass"] == [[3,4]]


def test_dark_jerseys_are_not_merged_by_bright_floor_outliers():
    from backend.tracking import _team_centers, _team
    rng = np.random.default_rng(0)
    colors = np.array([[40,40,70]]*20 + [[38,28,148]]*20 + [[114,133,176]]*9)
    samples = colors + rng.normal(0,8,colors.shape)
    rng.shuffle(samples)
    players = [dict(color=c) for c in samples]
    centers = _team_centers(players)
    assert _team(players[np.argmin(samples[:,2])]['color'],centers) != _team(
        players[np.argmin(np.linalg.norm(samples-[38,28,148],axis=1))]['color'],centers)
