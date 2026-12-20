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
