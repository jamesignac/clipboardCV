import gzip
import json

import numpy as np
import pytest

from backend import court, vision
from tools import actions


def player(x, color=(190, 190, 190), score=.9):
    return dict(box=[x-.025, .25, x+.025, .45], color=np.array(color, float),
                score=score, xy=[x*94, 20])


def frame(*players, shot=0, balls=()):
    return dict(players=list(players), shot=shot, matrix=np.eye(3).tolist(),
                motion=np.eye(3).tolist(), mapping="auto", balls=list(balls))


def test_occlusion_relinks_but_never_fills_long_gap_or_crosses_cut():
    frames = [frame(player(.4)), frame(player(.401))] + [frame() for _ in range(7)]
    frames.extend([frame(player(.412)), frame(player(.412), shot=1)])
    vision.track(frames)
    assert frames[0]["players"][0]["id"] == frames[-2]["players"][0]["id"]
    assert frames[-1]["players"][0]["id"] != frames[-2]["players"][0]["id"]
    assert not any(f["players"] for f in frames[2:-2])


def test_distant_lookalike_does_not_reuse_id():
    frames = [frame(player(.2)), frame(player(.21)), frame(), frame(player(.8))]
    vision.track(frames)
    assert frames[-1]["players"][0]["id"] != frames[0]["players"][0]["id"]


def test_crossing_teams_keep_ids():
    frames = [frame(player(x), player(1-x, (30, 30, 160))) for x in (.46, .49, .51, .54)]
    vision.track(frames)
    assert all([p["id"] for p in f["players"]] == [1, 2] for f in frames)


def test_stable_lineup_resolves_one_uncertain_jersey():
    frames = [frame(*(player(.08+.09*j, (shade,)*3) for j,shade in enumerate(
        [210]*4 + [40]*5 + [100 if i < 6 else 150]))) for i in range(10)]
    vision.track(frames)
    for f in frames:
        assert [p["team"] for p in f["players"]] == [0]*4 + [1]*5 + [0]


def test_recover_established_identity_after_two_seconds():
    frames = [frame(player(.2)) for _ in range(5)] + [frame() for _ in range(16)]
    frames.extend(frame(player(.35)) for _ in range(5))
    vision.track(frames)
    assert frames[0]['players'][0]['id'] == frames[-1]['players'][0]['id']
    assert not any(f['players'] for f in frames[5:-5])


def test_ambiguous_return_or_new_shot_does_not_join_tracks():
    for shot, prior in [(0,[.25,.35]), (1,[.3])]:
        frames = [frame(*(player(x) for x in prior)) for _ in range(5)] + [frame() for _ in range(16)]
        frames.extend(frame(player(.3),shot=shot) for _ in range(5))
        vision.track(frames)
        assert frames[-1]['players'][0]['id'] not in {p['id'] for p in frames[0]['players']}


def test_opponent_on_same_spot_after_occlusion_gets_a_separate_id():
    frames = [frame(player(.4,(174,)*3)) for _ in range(6)] + [frame() for _ in range(4)]
    frames.extend(frame(player(.4,(90,)*3)) for _ in range(6))
    vision.track(frames)
    first, last = frames[0]['players'][0], frames[-1]['players'][0]
    assert first['id'] != last['id']
    assert first['team'] != last['team']


def test_bulk_calibration_jump_keeps_continuous_image_tracks():
    frames = [frame(*(player(x) for x in (.1,.3,.55,.72))) for _ in range(8)]
    for f in frames[4:]:
        for p in f['players']:
            p['xy'][1] += 16
    vision.track(frames)
    assert all([p['id'] for p in f['players']] == [1,2,3,4] for f in frames)


def test_brief_handler_confusion_does_not_reverse_the_entire_board():
    from backend.possession import assign
    frames = [dict(shot=0,t=i/8,handler=h,players=[dict(id=1,team=0),dict(id=2,team=1)])
              for i,h in enumerate([1]*8+[2]*5+[1]*10+[2]*9)]
    assign(frames)
    assert [f['offense'] for f in frames] == [0]*23+[1]*9
    frames[10]['corrected'] = True
    assign(frames)
    assert frames[10]['offense'] == 1


def test_stationary_false_positive_and_fast_pass_do_not_assign_handler():
    frames = [frame(dict(player(.5), id=1), balls=[[.15, .08, .41]]) for _ in range(10)]
    for i, x in enumerate((.38, .5, .62)):
        frames[i+4]["balls"].append([x, .35, .86])
    vision.control(frames)
    assert frames[0]["ball"] is None
    assert frames[5]["ball"] == [.5, .35]
    assert frames[5]["handler"] is None


def test_hidden_ball_expires_and_resets_on_cut():
    frames = [frame(dict(player(.4), id=1)) for _ in range(7)]
    frames[0]["balls"] = [[.41, .35, .93]]
    frames[5]["balls"] = [[.42, .35, .95]]
    frames[6]["shot"] = 1
    vision.control(frames)
    assert frames[1]["handler"] == 1 and frames[1]["inferred"]
    assert frames[4]["handler"] is None
    assert frames[6]["handler"] is None


def test_reanchor_handles_estimates_and_stops_at_cut():
    frames = [frame(dict(player(.4), id=1)), frame(dict(id=1, xy=[20, 5], estimated=True)),
              frame(dict(player(.42), id=1)), frame(shot=1)]
    court.reanchor(frames, 0, [[0,0],[1,0],[1,1],[0,1]], [[0,0],[94,0],[94,50],[0,50]])
    assert frames[1]["players"][0]["xy"] == pytest.approx([38.54, 22.5])
    assert frames[3]["mapping"] == "auto"


def test_exchange_uses_frame_id_after_break_and_ignores_missing_actors(tmp_path, monkeypatch):
    monkeypatch.setattr(actions, "DATA", tmp_path)
    with gzip.open(tmp_path/"game.gz", "wt") as out:
        for index in (0, 101):
            print(json.dumps(dict(frameIdx=index, awayPlayers=[], homePlayers=[
                dict(playerId=1, xyz=[0,0,0]), dict(playerId=2, xyz=[3,4,0]),
                dict(playerId=None, xyz=[3,4,0])])), file=out)
    rows = [dict(kind="handoff", complete=True, actors=[1, b], start=101, end=101)
            for b in (2, None, 3)]
    assert list(actions.exchanges("game", rows)) == [(5., True)]


def test_same_exchange_has_only_one_label():
    rows = [dict(kind="pass", complete=True, actors=[1, 2], start=100, end=106),
            dict(kind="handoff", complete=True, actors=[1, 2], start=111, end=111),
            dict(kind="pass", complete=True, actors=[2, 1], start=115, end=117)]
    assert [(r["kind"], r["start"]) for r in actions.transfers(rows)] == [
        ("handoff", 100), ("pass", 115)]
    assert rows[0]["kind"] == "pass"
    rows[1]["chance"] = "another chance"
    assert [r["kind"] for r in actions.transfers(rows)] == ["pass", "pass"]
