"""Conservative rim-centered field goal suggestions, independent of possession."""
from math import hypot


def rim_ball(detections, shape):
    """Ball center in rim diameters, positive down. Use the original detector pass."""
    rim = next((box for kind,box,_ in detections if kind=='rim'),None)
    ball = next(((box,score) for kind,box,score in detections if kind=='ball'),None)
    if rim is None or ball is None:
        return None
    l,t,r,b = map(float,rim)
    x,y,u,v = map(float,ball[0])
    aspect = shape[0]/shape[1]
    width = r-l
    if (not .012 <= width <= .16 or l <= 0 or r >= 1 or
            not .18 <= (u-x)/width <= .95 or not .18 <= (v-y)*aspect/width <= .95):
        return None
    dx,dy = (x+u-l-r)/(2*width),(y+v-t-b)*aspect/(2*width)
    if abs(dx) <= 4 and -4 <= dy <= 3:
        return [round(dx,4),round(dy,4),round(float(ball[1]),4)]


def _release(fs, i):
    """Require sustained direct control followed by a lift toward head height."""
    for j in range(i-1,max(-1,i-17),-1):
        f = fs[j]
        h, ball = f.get('handler'), f.get('ball')
        if h is None or not ball or f.get('inferred') or fs[i]['t']-f['t'] > 2:
            continue
        box = next((p.get('box') for p in f['players'] if p['id']==h),None)
        if not box or ball[1] > box[1]+.32*(box[3]-box[1]):
            continue
        prior = [a for a in fs[max(0,j-5):j] if a.get('handler')==h and
                 not a.get('inferred') and a.get('ball')]
        if len(prior)>=2 and max(a['ball'][1] for a in prior)-ball[1] > .15*(box[3]-box[1]):
            return j,[h]
    return max(0,i-2),[]


def _follow(points, i, x, y):
    """Follow a roll or rebound for up to 1.25 s. Ignore isolated jumps."""
    path = [(i,x,y)]
    for j,a,b,c in points:
        if i<j<=i+10 and c>=.3:
            k,u,v = path[-1]
            if j-k<=3 and hypot(a-u,b-v)<=2.25*(j-k):
                path.append((j,a,b))
    return path


def _finish(fs, path, bounce):
    i = path[0][0]
    wide = False
    for n,(j,a,b) in enumerate(path):
        later = [(k,c,d) for k,c,d in path[n+1:] if k<=j+3]
        if abs(a)<=.55 and .28<=b<=1.35:
            if wide:
                break
            # After a bounce the ball can drop in front of the net. Demand
            # another centered observation at rim height before calling it in.
            if bounce and not any(abs(c)<=.35 and -.5<=d<=.2
                                  for k,c,d in path[:n] if j-2<=k and k>i):
                break
            lower = next((k for k,c,d in later if d>b+.28 and abs(c)<1.1),None)
            if lower is not None:
                return 'made',lower,'Ball descended through the rim area and continued below it.'
        if abs(a)>=.8 and b<1.8:
            wide = True
            away = next((k for k,c,d in later if a*c>0 and abs(c)>abs(a) and d>=b-.2),None)
            if (bounce and b<1.3) or (away is not None and b>=.2):
                return 'missed',away or j,'Ball moved away from the rim without a visible drop through the net.'
    return 'unknown',min(i+4,len(fs)-1),'Ball reached the rim area. Finish unclear.'


def _attempts(fs):
    points = [(i,*f['rim_ball']) for i,f in enumerate(fs) if f.get('rim_ball')]
    until = -1
    for i,x,y,score in points:
        if i<=until or abs(x)>.67 or not -.7<=y<=.55 or score<.25:
            continue
        before = [(j,a,b) for j,a,b,c in points if i-4<=j<i and c>=.38]
        # At 8 Hz a fast descent may skip the rim itself. Require consecutive
        # samples bracketing the hoop when the first near point is below it.
        crossing = any(j==i-1 and b<-.25 and abs(a)<1.2 and
                       abs((a*y-x*b)/(y-b))<.55 for j,a,b in before if y>.15)
        if y>.15 and not crossing:
            continue
        path = _follow(points,i,x,y)
        approach = any(hypot(a,b)>=.85 and b<.4 and
                       (b<y-.3 or abs(a)>abs(x)+.55) for j,a,b in before)
        lift = any(b>.8 and abs(a)<2 for j,a,b in before) and y<-.15
        bounce = any(b<y-.18 and j<=i+2 for j,a,b in path[1:])
        rebound = score>=.6 and bounce and any(abs(a)>=.85 and b<1.3 for j,a,b in path[1:])
        if not (approach or lift or crossing or rebound):
            continue
        outcome,end,evidence = _finish(fs,path,bounce)
        start,actors = _release(fs,i)
        yield dict(kind='shot',start=fs[start]['t'],contact=fs[i]['t'],end=fs[end]['t'],
                   actors=actors,outcome=outcome,evidence=evidence,source='suggested')
        until = max(end,i+7)


def segments(frames):
    """Start a new 8 Hz sequence at camera cuts or discontinuities in the film."""
    segment = []
    for frame in frames:
        if segment and (frame['shot'] != segment[-1]['shot'] or frame['t']-segment[-1]['t']>.25):
            yield segment
            segment = []
        segment.append(frame)
    if segment:
        yield segment


def attempts(frames):
    return [event for segment in segments(frames) for event in _attempts(segment)]
