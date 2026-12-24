from backend.actions import infer
from backend.shots import rim_ball


def sequence(points):
    return [dict(t=i/8, shot=0, players=[], rim_ball=[*p,.85] if p else None)
            for i,p in enumerate(points)]


def test_descent_through_moving_rim_is_one_make():
    frames = sequence([(2,-2),(1,-1),(.1,-.2),(0,.48),(-.15,1.15),(-.4,2)])
    event, = infer(frames)
    assert event['kind'] == 'shot' and event['outcome'] == 'made'
    assert event['actors'] == []
    assert event['start'] <= event['contact'] < event['end']


def test_rim_bounce_out_is_missed_and_roll_in_is_made():
    points = [(-1,-1),(-.2,-.2),(.1,-.65),(.5,-.46)]
    miss, = infer(sequence(points+[(1.2,-.25),(2,.45)]))
    assert miss['outcome'] == 'missed'
    made, = infer(sequence(points+[(.2,-.2),(.1,.46),(.2,1.1)]))
    assert made['outcome'] == 'made'


def test_no_result_across_camera_cut_or_when_ball_disappears():
    frames = sequence([(2,-2),(1,-1),(.1,-.2),None,(0,.48),(.1,1.2)])
    frames[4]['shot'] = frames[5]['shot'] = 1
    attempt, = infer(frames)
    assert attempt['outcome'] == 'unknown'
    assert attempt['end'] <= frames[3]['t']
    assert infer(sequence([(0,.45)]*12)) == []
    assert infer(sequence([(0,-.23)]*10+[(0,.5)]*7)) == []
    assert infer(sequence([(1,1.2),(0,.9),(-1,1.2)])) == []


def test_shot_survives_possession_change_and_uses_release_before_rebound():
    frames = sequence([None]*4+[(1.2,-1.3),(.05,-.15),(.1,.5),(.2,1.1)]+[None]*4)
    for i,f in enumerate(frames):
        f.update(players=[dict(id=1,team=0,xy=[25,20],box=[.3,.3,.4,.6]),
                          dict(id=2,team=1,xy=[8,22])],handler=1 if i<4 else 2 if i>=6 else None)
        if i<4:
            f['ball'] = [.35,.31 if i==3 else .48]
    shot, = [e for e in infer(frames) if e['kind']=='shot']
    assert shot['actors'] == [1] and shot['outcome'] == 'made'


def test_ball_coordinates_follow_the_hoop_and_use_square_pixels():
    for x in (.2,.7):
        rim = ('rim',[x-.025,.2,x+.025,.22],.9)
        ball = ('ball',[x-.01,.29,x+.01,.33],.8)
        assert rim_ball([ball,rim],(500,1000,3)) == [0,1,.8]
        assert rim_ball([rim],(500,1000,3)) is None
        assert rim_ball([rim,('ball',[0,0,.2,.4],.85)],(500,1000,3)) is None


def test_outlier_and_long_rim_roll_do_not_force_a_miss():
    frames = sequence([(1,-1),(.1,-.2),(-3,-2.8)]+[(0,-.1)]*5+[(.1,.4),None,(.1,1.2)])
    event, = infer(frames)
    assert event['outcome'] == 'made'
    assert event['end'] == frames[-1]['t']


def test_fast_shot_can_cross_between_samples_but_a_side_bounce_is_ambiguous():
    event, = infer(sequence([(2,-2),(.8,-1),(.1,.4),(.2,1),(.3,1.8)]))
    assert event['outcome'] == 'made'
    event, = infer(sequence([(1,-1),(.1,-.2),(-.2,-.7),(-.7,0),(-.4,.6),(-.2,1.2)]))
    assert event['outcome'] == 'unknown'


def test_discontinuous_time_and_weak_net_detection_cannot_complete_a_make():
    frames = sequence([(1,-1),(.1,-.2),(.05,.5),(.1,1.4)])
    frames[-1]['t'] += 2
    event, = infer(frames)
    assert event['outcome'] == 'unknown' and event['end'] < 1
    frames[-1]['t'] = 3/8
    frames[-1]['rim_ball'][2] = .19
    event, = infer(frames)
    assert event['outcome'] == 'unknown'


def test_different_shots_on_the_same_camera_are_separate():
    miss = [(1,-1),(.1,-.2),(.2,-.6),(.9,0),(1.4,.6)]
    make = [(1,-1),(.1,-.2),(.1,.5),(.2,1.2)]
    assert [e['outcome'] for e in infer(sequence(miss+[None]*6+make))] == ['missed','made']


def test_review_round_trip_retains_shot_evidence():
    from backend.main import Review, review
    frames = sequence([(-1,-1),(.1,-.2),(.05,.5),(.1,1.4)])
    result = review(Review(frames=frames))
    assert result['events'][0]['outcome'] == 'made'
    assert review(Review(frames=result['frames'],offense=1))['events'] == result['events']
