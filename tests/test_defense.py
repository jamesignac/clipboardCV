import pytest

from backend.actions import infer


def play(handlers):
    return [dict(t=i/8, shot=0, handler=h, ball=[.44,.54] if h else None, players=[
        dict(id=1,team=0,xy=[12,25],box=[.38,.4,.46,.7]),
        dict(id=2,team=1,xy=[10,26],box=[.43,.39,.51,.69]),
        dict(id=3,team=0,xy=[8,22],box=[.24,.4,.32,.7])])
        for i,h in enumerate(handlers)]


def after_shot(recoverer, made=False):
    frames = play([1]*5+[None]*4+[recoverer]*6)
    frames[4]['ball'] = [.42,.41]
    points = [(1,-1),(.1,-.2)]+([(0,.5),(0,1.2)] if made else [(.2,-.6),(1.2,0)])
    for f,p in zip(frames[5:],points):
        f['rim_ball'] = [*p,.9]
    return frames


@pytest.mark.parametrize('actor,side',[(1,'offensive'),(3,'offensive'),(2,'defensive')])
def test_first_control_after_miss_is_one_rebound_not_a_steal_or_pass(actor,side):
    events = infer(after_shot(actor))
    rebound, = [e for e in events if e['kind']=='rebound']
    assert rebound['side']==side and rebound['actors']==[actor]
    assert rebound['start']==9/8 and rebound['source']=='suggested'
    assert not any(e['kind'] in ('steal','pass','handoff') for e in events)


def test_made_basket_hidden_finish_cut_and_inferred_control_are_excluded():
    for mode in ('made','unknown','cut','inferred','gap'):
        frames = after_shot(2, made=mode=='made')
        if mode=='unknown':
            del frames[8]['rim_ball']
        for f in frames[9:]:
            if mode=='cut': f['shot'] = 1
            if mode=='inferred': f['inferred'] = True
            if mode=='gap': f['t'] += 2
        assert not any(e['kind'] in ('rebound','steal') for e in infer(frames))


def test_steal_needs_a_live_ball_and_confirmed_control_change():
    fs = play([1]*6+[None]+[2]*6)
    event, = [e for e in infer(fs) if e['kind']=='steal']
    assert event['actors']==[2] and event['start']==7/8
    for f in fs[7:]:
        f['inferred'] = True
    assert not any(e['kind']=='steal' for e in infer(fs))
    for sequence in ([1]*5+[2]*2+[1]*6, [1]*5+[None]*13+[2]*5):
        assert not any(e['kind']=='steal' for e in infer(play(sequence)))
    fs = play([1]*5+[2]*6)
    for f in fs:
        f['players'][1]['xy'] = [40,40]
    assert not any(e['kind']=='steal' for e in infer(fs))


def test_interception_and_no_steal_across_cut_or_recent_rim_activity():
    fs = play([1]*6+[None]*3+[2]*6)
    for i,f in enumerate(fs):
        f['players'][1]['xy'] = [40,40]
        f['ball'] = [.4+.06*min(4,max(0,i-5)),.5]
    steal, = [e for e in infer(fs) if e['kind']=='steal']
    assert steal['actors']==[2]
    for f in fs[9:]:
        f['shot'] = 1
    assert not any(e['kind']=='steal' for e in infer(fs))
    for f in fs:
        f['shot'] = 0
    for f in fs[6:9]:
        f['rim_ball'] = [1.2,.6,.8]
    assert not any(e['kind']=='steal' for e in infer(fs))


def test_rebound_never_uses_predictions_or_a_different_basket():
    fs = after_shot(2)
    for f in fs[9:]:
        f['players'][1]['estimated'] = True
    assert not any(e['kind']=='rebound' for e in infer(fs))
    assert not any(e['kind']=='rebound' for e in infer(after_shot(2),basket='right'))


def contest():
    frames = play([1]*5+[None]*3+[2]*6)
    for f,xy in zip(frames[3:],[[.42,.49],[.43,.41],[.46,.33],[.41,.42],[.38,.48]]):
        f['ball'] = xy
    return frames


def test_visible_deflection_is_block_then_rebound():
    events = infer(contest())
    block, = [e for e in events if e['kind']=='block']
    assert block['actors']==[2,1] and block['start']==5/8
    rebound, = [e for e in events if e['kind']=='rebound']
    assert rebound['side']=='defensive' and rebound['actors']==[2]
    assert not any(e['kind']=='steal' for e in events)


def test_sideways_deflection_must_continue_away_from_contact():
    frames = contest()
    frames[6]['ball'] = [.39,.33]
    frames[7]['ball'] = [.33,.35]
    block, = [e for e in infer(frames) if e['kind']=='block']
    assert block['actors']==[2,1]
    frames[7]['ball'] = [.51,.33]
    assert not any(e['kind']=='block' for e in infer(frames))


def test_control_must_repeat_before_another_player_takes_over():
    frames = after_shot(2)
    frames[10]['handler'] = 3
    rebound, = [e for e in infer(frames) if e['kind']=='rebound']
    assert rebound['start']==11/8


@pytest.mark.parametrize('mode',['uncontested','rising','teammate','cut','inferred','low','missing'])
def test_contest_alone_is_not_a_block(mode):
    frames = contest()
    if mode=='uncontested':
        for f in frames:
            f['players'][1]['box'] = [.8,.4,.9,.7]
    if mode=='rising': frames[6]['ball'] = [.48,.24]
    if mode=='teammate':
        for f in frames: f['players'][1]['team'] = 0
    if mode=='cut':
        for f in frames[5:]: f['shot'] = 1
    if mode=='inferred':
        for f in frames[:5]: f['inferred'] = True
    if mode=='low':
        for f in frames: f['ball'] = [.44,.54]
    if mode=='missing': frames[5]['ball'] = None
    assert not any(e['kind']=='block' for e in infer(frames))


def test_caption_check_pairs_each_rebound_with_one_miss():
    from tools.defense_check import labels
    text = """jersey_color white made a 2PT Shot which result was miss
jersey_color blue made a Block
jersey_color blue made a Rebound
jersey_color white made a Steal
jersey_color white made a 3PT Shot which result was made
jersey_color white made a Rebound"""
    assert labels(text)=={'defensive','block','steal'}
    assert labels(text.replace('result was made','result was miss'))=={
        'defensive','offensive','block','steal'}
