"""Review suggestions from observed touches, ball motion and team changes at 8 Hz."""
from collections import Counter
from math import dist, hypot

from .shots import segments


def _near_basket(p, basket, radius):
    if not p.get('xy'):
        return False
    rims = {'left':(5.25,25), 'right':(88.75,25)}
    return any(dist(p['xy'],rim)<=radius for side,rim in rims.items()
               if basket is None or side==basket)


def _direct(frame, players):
    p = players.get(frame.get('handler'))
    if p and not frame.get('inferred') and (frame.get('ball') or frame.get('corrected')):
        return p


def _secured(touches, i):
    """A lone nearest-player assignment is often a tip or a player under the ball."""
    p = touches[i]
    q = next((q for q in touches[i+1:i+4] if q),None)
    return p and q and q['id']==p['id'] and q['team']==p['team']


def _height(p):
    box = p.get('box')
    return box[3]-box[1] if box else 0


def _turned_away(frames):
    """A layup changing direction short of the basket, accounting for camera motion."""
    points = [f.get('rim_ball') for f in frames]
    if not all(p and p[2]>=.38 for p in points):
        return False
    (u,v,_),(x,y,_),(a,b,_),(c,d,_) = points
    return (1<abs(x)<3.5 and abs(y)<1.1 and u*x>0 and a*x>0 and c*x>0
            and abs(u)>abs(x)+.18 and abs(a)>abs(x)+.18 and abs(c)>abs(a)
            and v>y and d>y+.25)


def _blocks(fs, players, touches, shots, offense, basket):
    # A shot can be blocked before reaching the hoop. Require a rising ball,
    # an opponent within reach and a sharp deflection, not just a nearby defender.
    last = -10
    for i in range(3,len(fs)-2):
        t = fs[i]['t']
        if t-last<1.25 or any(s['contact']-.9<=t<=s['end']+.75 for s in shots):
            continue
        xys = [f.get('ball') for f in fs[i-1:i+3]]
        if not all(xys):
            continue
        (x0,y0),(x,y),(x1,y1),(x2,y2) = xys
        if y0<=y:
            continue
        team = offense if offense is not None else fs[i-1].get('offense')
        recent = [p for p in touches[max(0,i-5):i] if p and p['team']==team]
        if len(recent)<2:
            continue
        shooter = players[i].get(recent[-1]['id'])
        if not shooter or sum(p['id']==shooter['id'] for p in recent)<2:
            continue
        h = _height(shooter)
        if h<=0 or not _near_basket(shooter,basket,24):
            continue
        a,b,c,_ = shooter['box']
        if abs(x-(a+c)/2)*1.78>.75*h or not -.65*h<y-b<.05*h:
            continue
        # Judge motion in player heights. Large jumps are usually detector switches.
        if max(hypot(1.78*(x-u),y-v) for u,v in ((x0,y0),(x1,y1)))>.85*h:
            continue
        if not any(f.get('ball') and f['ball'][1]-y>.24*h for f in fs[max(0,i-4):i]):
            continue
        sharp_drop = (y0-y>.08*h and y1-y>.08*h and y2>y1 and y2-y>.2*h and
                      ((x1-x)*(x-x0)<=0 or y1-y>.18*h))
        # A swat can send the ball sideways. Require an abrupt turn of at least
        # 90 degrees, followed by continued motion in that direction.
        dx,dy = (x-x0)*1.78,y-y0
        du,dv = (x1-x)*1.78,y1-y
        sideways = (dy<-.14*h and abs(du)>.16*h and abs(dv)<abs(du)
                    and dx*du+dy*dv<=0 and (x2-x1)*du>0
                    and hypot((x2-x1)*1.78,y2-y1)<.85*h)
        if not (sharp_drop or sideways or _turned_away(fs[i-1:i+3])):
            continue
        rim = fs[i].get('rim_ball')
        if rim and (rim[1]>1.5 or hypot(*rim[:2])<.8):
            continue
        candidates = []
        for p in players[i].values():
            height = _height(p)
            if p['team']==team or height<=0:
                continue
            l,top,r,_ = p['box']
            u,v = (x-(l+r)/2)*1.78/height,(y-top)/height
            if abs(u)<.43 and -.48<v<.08:
                candidates.append((hypot(u,v+.15),p['id']))
        if candidates:
            last = t
            yield dict(kind='block',actors=[min(candidates)[1],shooter['id']],
                       start=t,end=fs[i+2]['t'],source='suggested',
                       evidence='A rising ball changed direction within reach of a defender above shoulder height.')


def _ricochet(fs, contact):
    """For an unclear finish, require a bounce back up followed by a lateral exit."""
    points = [f['rim_ball'] for f in fs if contact<=f['t']<=contact+1.25
              and f.get('rim_ball') and f['rim_ball'][2]>=.35]
    if len(points)<4:
        return False
    for i,(_,y,_) in enumerate(points[1:],1):
        if y<points[0][1]-.23 and any(abs(a)>.75 and b>y+.4 for a,b,_ in points[i+1:]):
            return not any(abs(a)<.32 and b>.35 for a,b,_ in points)
    return False


def _rebounds(fs, players, touches, shots, blocks, offense, basket):
    chances = sorted(shots+blocks,key=lambda e:e.get('contact',e['start']))
    for n,event in enumerate(chances):
        contact = event.get('contact',event['start'])
        if event.get('outcome')=='made' or (event.get('outcome')=='unknown' and not _ricochet(fs,contact)):
            continue
        start = next(i for i,f in enumerate(fs) if f['t']==event['start'])
        shooter = players[start].get(event['actors'][-1]) if event['actors'] else None
        team = shooter['team'] if shooter else offense
        if team is None:
            votes = Counter(p['team'] for p in touches[max(0,start-12):start+1] if p)
            if not votes or max(votes.values())<3 or votes[0]==votes[1]:
                continue
            team = votes.most_common(1)[0][0]
        stop = contact+2
        if n+1<len(chances):
            stop = min(stop,chances[n+1].get('contact',chances[n+1]['start']))
        for i in range(start+1,len(fs)):
            t = fs[i]['t']
            if t>=stop:
                break
            if t<contact+.25 or not _secured(touches,i):
                continue
            point = fs[i].get('rim_ball')
            if point and point[2]>.35 and point[1]<.5 and abs(point[0])<2:
                continue
            p = touches[i]
            if p.get('box') and fs[i].get('ball') and fs[i]['ball'][1]<p['box'][1]-.1*_height(p):
                continue
            # A player can be unmapped at the catch. Check the same track
            # immediately afterward, never a forecast or another player's spot.
            location = p
            if not p.get('xy') and point:
                location = next((row[p['id']] for row in players[i+1:i+4]
                                 if p['id'] in row and row[p['id']].get('xy')),p)
            if not _near_basket(location,basket,23):
                if point or not p.get('xy'):
                    continue
                break
            if shooter and shooter.get('xy') and p.get('xy') and abs(shooter['xy'][0]-p['xy'][0])>47:
                break
            side = 'offensive' if p['team']==team else 'defensive'
            yield dict(kind='rebound',side=side,actors=[p['id']],start=t,
                       end=min(fs[-1]['t'],t+.5),source='suggested',
                       evidence='First repeated control near the basket after a possible miss or block.')
            break


def _steals(fs, players, touches, chances, offense):
    last = -10
    for i in range(1,len(fs)):
        f = fs[i]
        team = fs[i-1].get('offense')
        if team is None or team==f.get('offense') or (offense is not None and team!=offense):
            continue
        if f['t']-last<1.5 or any(e['start']<=f['t']<=e.get('contact',e['start'])+2 for e in chances):
            continue
        # Even an unclassified shot can be followed by a rebound or inbound.
        if sum(bool(q.get('rim_ball') and q['rim_ball'][2]>.4)
               for q in fs[max(0,i-8):i+1])>=3:
            continue
        p = touches[i]
        if not _secured(touches,i) or p['team']==team:
            continue
        prior = [j for j in range(max(0,i-9),i) if touches[j] and touches[j]['team']==team]
        if len(prior)<3 or f['t']-fs[prior[-1]]['t']>1:
            continue
        j = prior[-1]
        former = touches[j]['id']
        close = False
        for row in players[j:i+1]:
            a,b = row.get(former,{}).get('xy'),row.get(p['id'],{}).get('xy')
            if a and b and dist(a,b)<=8:
                close = True
                break
        # An interception can happen far from the passer. Look for a visible
        # ball traveling between the two touches before crediting the defender.
        flight = [q['ball'] for q in fs[j:i+1] if q.get('ball')]
        intercepted = (len(flight)>=4 and abs(flight[0][0]-flight[-1][0])>.12 and
                       abs(flight[0][1]-flight[-1][1])<.18 and
                       all(dist(a,b)<.24 for a,b in zip(flight,flight[1:])))
        if close or intercepted:
            last = f['t']
            yield dict(kind='steal',actors=[p['id']],start=f['t'],end=min(fs[-1]['t'],f['t']+.5),
                       source='suggested',evidence='Sustained change of control after '+
                       ('close pressure.' if close else 'a possible interception.'))


def recoveries(frames, attempts, offense=None, basket=None):
    events = []
    for fs in segments(frames):
        players = [{p['id']:p for p in f['players'] if not p.get('estimated')} for f in fs]
        touches = [_direct(f,row) for f,row in zip(fs,players)]
        shots = [s for s in attempts if fs[0]['t']<=s['contact']<=fs[-1]['t']]
        blocks = list(_blocks(fs,players,touches,shots,offense,basket))
        events.extend(blocks)
        events.extend(_rebounds(fs,players,touches,shots,blocks,offense,basket))
        events.extend(_steals(fs,players,touches,shots+blocks,offense))
    return events
