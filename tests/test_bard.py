import numpy as np
from tools import video_benchmark as vb


def test_reference_footage_is_split_by_game():
    games = set()
    for c in vb.CASES:
        game = c['steal'].split('/')[0]
        assert game not in games
        games.add(game)
        if 'assist' in c:
            assert c['assist'].split('/')[0] == game
            assert c['assist'] != c['steal']
    assert len(games) == 20


def test_ball_uses_pixel_distance_and_counts_background_false_positives():
    boxes = [[50,50,20,20]]
    assert vb.ball_hit([.6,.3],boxes,100,200)
    assert not vb.ball_hit([.6,.37],boxes,100,200)
    assert not vb.ball_hit(None,boxes,100,200)
    assert not vb.ball_hit([.6,.3],[],100,200)


def test_team_flip_requires_known_same_shot_teams():
    frames = [dict(t=i/8, offense=o, shot=int(i>2)) for i,o in enumerate([0,0,1,0,None,1])]
    assert vb.switches(frames) == [.25]


def test_missing_calibration_is_counted_separately():
    assert vb.residuals(None, [[0,0,0,0]]) == []
    assert vb.residuals(np.diag([94,50,1]).tolist(), [[400,225,47,25]]) == [0.0]
