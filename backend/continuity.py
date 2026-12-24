"""Short-gap court motion and within-shot uniform matching at 8 Hz."""
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

MODEL = Path(__file__).resolve().parents[1]/'models'/'continuity.json'


@lru_cache(maxsize=1)
def weights():
    return json.loads(MODEL.read_text())


def uniform(image, box):
    """Color distributions from the jersey, shorts, legs and shoes, excluding the head."""
    h,w = image.shape[:2]
    x,y,r,b = (np.asarray(box)*[w,h,w,h]).astype(int)
    if r-x < 12 or b-y < 40 or x < 1 or r >= w-1 or b >= h-1:
        return None
    patch = cv2.resize(image[y:b,x:r], (24,48), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(patch,cv2.COLOR_BGR2LAB)
    parts = []
    for top,end,pad in [(10,21,5),(21,29,5),(29,40,3),(40,48,2)]:
        band = lab[top:end,pad:-pad]
        lum = cv2.calcHist([band],[0],None,[12],[0,256]).ravel()
        chroma = cv2.calcHist([band],[1,2],None,[10,10],[68,188,68,188]).ravel()
        parts.extend([lum/lum.sum(),chroma/max(chroma.sum(),1)])
    return np.concatenate(parts)


def comparison(a,b):
    # Separate luminance and color per band. Square roots reduce dominant floor pixels.
    diff = (np.sqrt(a)-np.sqrt(b)).reshape(4,112)**2
    return np.concatenate([diff[:,:12].sum(1),diff[:,12:].sum(1)])


def similarity(a,b):
    net = weights()['appearance']
    hidden = np.maximum(0, comparison(a,b) @ net['input'] + net['bias'])
    return float(1/(1+np.exp(-np.clip(hidden @ net['output'] + net['offset'],-40,40))))


def velocity(points):
    """Least-squares slope over the last four observed samples, in feet per sample."""
    return np.asarray([-.3,-.1,.1,.3]) @ np.asarray(points)


def curve(delta,v,w,n,s):
    # Tangent correction to linear interpolation, zero at both measured endpoints.
    return s*(1-s)*((1-s)*(n*v-delta) - s*(n*w-delta))


def _edge(frames, i, pid, step):
    points = []
    for offset in range(4):
        j = i+step*offset
        if not 0 <= j < len(frames):
            return None
        f = frames[j]
        if f['shot'] != frames[i]['shot'] or abs(f['t']-frames[i]['t']-step*offset/8) > .01:
            return None
        p = next((p for p in f['players'] if p['id']==pid), None)
        if not p or p.get('estimated') or not p.get('xy'):
            return None
        points.append(p['xy'])
    steps = np.diff(points,axis=0)
    if np.max(np.linalg.norm(steps,axis=1)) > 4 or np.max(np.linalg.norm(np.diff(steps,axis=0),axis=1)) > 3:
        return None
    return step*velocity(points)


def project_missing(frames):
    """Rebuild display-only paths after tracking or review. Never feed them to tactics."""
    motion = weights()['motion']
    for f in frames:
        f.pop('projections',None)
    for i,frame in enumerate(frames[:-1]):
        present = {p['id'] for p in frames[i+1]['players'] if p.get('xy') and not p.get('estimated')}
        for p in frame['players']:
            pid = p['id']
            if pid in present or not p.get('xy') or p.get('estimated'):
                continue
            v = _edge(frames,i,pid,-1)
            if v is None:
                continue
            origin = np.asarray(p['xy'])
            gap = []
            w = None
            for j in range(i+1,min(i+26,len(frames))):
                f = frames[j]
                if f['shot'] != frame['shot'] or abs(f['t']-frame['t']-(j-i)/8) > .01:
                    break
                q = next((q for q in f['players'] if q['id']==pid),None)
                if q and q['team'] != p['team']:
                    break
                if q and q.get('xy') and not q.get('estimated'):
                    delta = np.subtract(q['xy'],origin)
                    n = j-i
                    if np.linalg.norm(delta) <= 3*n:
                        w = _edge(frames,j,pid,1)
                    break
                gap.append(f)
            for k,f in enumerate(gap,1):
                if w is not None:
                    s = k/n
                    xy = origin + s*delta + motion['curve'][n]*curve(delta,v,w,n,s)
                elif k <= 8:
                    xy = origin + v*motion['forward'][k]
                else:
                    break
                if not (0 <= xy[0] <= 94 and 0 <= xy[1] <= 50):
                    break
                if any(q['id']==pid and q.get('xy') for q in f['players']):
                    continue
                f.setdefault('projections',[]).append(dict(id=pid,team=p['team'],xy=xy.round(2).tolist(),
                    kind='bridge' if w is not None else 'forecast'))
