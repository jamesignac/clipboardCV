import json

import numpy as np
import pytest

from backend import continuity


def clip(xs):
    return [dict(t=i/8, shot=0, players=[] if x is None else [
        dict(id=1, team=0, xy=[x,20], box=[.1,.2,.3,.4])]) for i,x in enumerate(xs)]


def test_predict_short_loss_and_bridge_a_return_without_creating_tracks():
    frames = clip([10,11,12,13,14] + [None]*10 + [25,26,27,28])
    continuity.project_missing(frames)
    assert frames[9]['projections'][0]['xy'] == pytest.approx([19,20], abs=.3)
    assert frames[9]['projections'][0]['kind'] == 'bridge'
    assert not frames[9]['players']
    for f in frames[15:]:
        f['shot'] = 1
    continuity.project_missing(frames)
    assert frames[9]['projections'][0]['kind'] == 'forecast'
    assert 14 < frames[9]['projections'][0]['xy'][0] <= 20
    assert all('projections' not in f for f in frames[13:])
    json.dumps(frames,allow_nan=False)


def test_never_project_across_cut_or_from_unreliable_history():
    frames = clip([10,11,12,13,14,None,None])
    frames[6]['shot'] = 1
    continuity.project_missing(frames)
    assert 'projections' not in frames[6]
    frames[3]['players'][0]['estimated'] = True
    continuity.project_missing(frames)
    assert 'projections' not in frames[5]
    for xs in ([1,2,3,50,51,None], [89,90,91,93,94,None]):
        frames = clip(xs)
        continuity.project_missing(frames)
        assert 'projections' not in frames[-1]


def test_review_rebuilds_display_estimates_and_keeps_actions_separate():
    from backend.main import Review, review
    frames = clip([10,11,12,13,None,None])
    frames[-1]['projections'] = [{'id':99,'xy':[15,25]}]
    result = review(Review(frames=frames))
    assert not result['events']
    assert result['frames'][-1]['players'] == []
    prediction, = result['frames'][-1]['projections']
    assert prediction['id'] == 1 and prediction['kind'] == 'forecast'
    for f in result['frames'][:4]:
        f['players'][0]['team'] = 1
    revised = review(Review(frames=result['frames']))
    assert revised['frames'][-1]['projections'][0]['team'] == 1


def test_appearance_distinguishes_same_uniform_different_accessories():
    a = np.full((100,40,3), 180, np.uint8)
    b = a.copy()
    b[55:] = [15,15,35]
    x,y = [continuity.uniform(im,[.05,0,.95,.95]) for im in (a,b)]
    assert continuity.similarity(x,x) > continuity.similarity(x,y)
    assert continuity.uniform(a,[0,0,.05,.05]) is None


def test_uniform_breaks_tie_between_two_teammates_and_stays_private():
    from backend.tracking import track
    def player(x, shade):
        im = np.full((100,40,3),180,np.uint8)
        im[55:] = shade
        return dict(xy=[x*94,20],box=[x-.02,.3,x+.02,.5],score=.95,color=np.full(3,180.),
                    uniform=continuity.uniform(im,[.05,0,.95,.95]))
    frames = []
    for i in range(26):
        players = []
        if i < 5:
            players = [player(.25,20),player(.35,180)]
        if i >= 21:
            players = [player(.3,20)]
        frames.append(dict(t=i/8,shot=0,players=players,motion=None,matrix=None))
    track(frames)
    assert frames[-1]['players'][0]['id'] == frames[0]['players'][0]['id']
    assert all('uniform' not in p for f in frames for p in f['players'])


def test_pan_recovery_when_camera_and_court_both_jump():
    from backend.tracking import track
    frames = []
    for i in range(8):
        players = []
        for j in range(5):
            x = .05 + .12*j + i*.05
            players.append(dict(box=[x,.3,x+.05,.5],xy=[10*j,10 if i<4 else 30],
                                color=np.full(3, 190.),score=.95))
        motion = [[1,0,0],[0,1,-.3],[0,0,1]] if i==4 else None
        frames.append(dict(shot=0,t=i/8,mapping='auto',matrix=None,motion=motion,players=players))
    track(frames)
    assert all([p['id'] for p in f['players']]==[1,2,3,4,5] for f in frames)


def test_occluded_closeups_do_not_outvote_clear_jerseys():
    from backend.tracking import _lineup_teams
    rows = [(i,dict(team=int(i>=10),score=.9,box=[.2,.2,.3,.4 if i<10 else .8],
                    xy=[20,20],uniform=np.ones(4))) for i in range(24)]
    assert _lineup_teams([], {1:rows}) == {1:0}


def test_truncated_jersey_is_not_a_reliable_team_vote():
    from backend.tracking import _lineup_teams
    rows = [(i,dict(team=1,score=.95,xy=None,box=[.2,.7,.3,1.])) for i in range(12)]
    rows += [(i,dict(team=0,score=.75,xy=[10,20],box=[.2,.3,.3,.6],uniform=np.ones(4)))
             for i in range(12,15)]
    assert _lineup_teams([], {1:rows}) == {1:0}
