"""Fit from public games only. Stage JSON separately from the served models."""
import json
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier

from backend.continuity import comparison, curve, uniform, velocity
from backend.vision import jersey
from tools.sportvu_check import windows, load_game
from tools.video_benchmark import CASES, ROOT


def trajectories(game):
    return np.array([[[f[k] for f in segment] for k in sorted(segment[0])]
                     for segment in windows(load_game(game))]).reshape(-1,40,2)


def fit_motion(paths):
    origin = paths[:,7]
    v = velocity(paths[:,4:8])
    motion = dict(forward=[0.], curve=[0.,0.], join=[0.,0.])
    for n in range(1,26):
        delta = paths[:,7+n]-origin
        if n <= 8:
            motion['forward'].append(float((v*delta).sum()/(v*v).sum()))
        if n < 2:
            continue
        w = velocity(paths[:,7+n:11+n])
        avg = (v+w)/2
        motion['join'].append(float((avg*delta).sum()/(avg*avg).sum()))
        s = np.arange(1,n)[:,None,None]/n
        residual = paths[:,8:7+n].transpose(1,0,2)-origin-s*delta
        correction = curve(delta,v,w,n,s)
        motion['curve'].append(float((residual*correction).sum()/(correction**2).sum()))
    return motion


def pairs(folder):
    frames = json.loads((folder/'tracks.json').read_text())['frames']
    video = cv2.VideoCapture(str(folder/'film.mp4'))
    rows = []
    try:
        for f in frames:
            ok, im = video.read()
            if not ok:
                raise ValueError(f'Missing frame in {folder}')
            row = {}
            for p in f['players']:
                if not p.get('box') or p['score'] < .7:
                    continue
                feature = uniform(im,p['box'])
                if feature is not None:
                    row[p['id']] = (p['team'],feature,jersey(im,p['box']))
            rows.append(row)
            video.grab()
            video.grab()
    finally:
        video.release()

    def pool(start):
        group = rows[start:start+4]
        return {k:(group[0][k][0],np.mean([r[k][1] for r in group],0),
                   np.mean([r[k][2] for r in group],0)) for k in group[0] if all(k in r for r in group)}

    for i in range(0,len(rows)-4,4):
        left = pool(i)
        for gap in (4,8,16,24):
            j = i+4+gap
            if j+4 > len(rows) or frames[i]['shot'] != frames[j+3]['shot']:
                continue
            right = pool(j)
            for a,(team,x,color) in left.items():
                if a not in right:
                    continue
                for b,(other,y,shade) in right.items():
                    if team == other:
                        yield comparison(x,y), a==b, -np.linalg.norm(color-shade)


def dataset(cases,run):
    # Cached detector IDs are weak labels. Keep different games for evaluation.
    rows = []
    for case in cases:
        for key in ('steal','assist'):
            if key in case:
                rows.extend(pairs(ROOT/run/Path(case[key]).with_suffix('')))
    return (np.asarray(a) for a in zip(*rows))


def fit_appearance():
    x,y,_ = dataset(CASES[:12],'revised')
    # Balance positive pairs against same-team impostors.
    rng = np.random.default_rng(11)
    idx = np.r_[np.where(y)[0], rng.choice(np.where(~y)[0],y.sum(),replace=False)]
    clf = MLPClassifier(hidden_layer_sizes=(12,),max_iter=350,random_state=11,early_stopping=True)
    clf.fit(x[idx],y[idx])
    print('Training pairs',len(idx))
    x,y,color = dataset(CASES[12:],'confirm')
    pred = clf.predict_proba(x)[:,1]
    print('Separate games',len(y),'pairs, AUC jersey / neural',roc_auc_score(y,color),roc_auc_score(y,pred))
    net = dict(input=clf.coefs_[0].tolist(),bias=clf.intercepts_[0].tolist(),
               output=clf.coefs_[1].ravel().tolist(),offset=float(clf.intercepts_[1][0]))
    logits = np.maximum(0,x@net['input']+net['bias']) @ net['output']+net['offset']
    np.testing.assert_allclose(pred,1/(1+np.exp(-logits)),atol=1e-6)
    return net


if __name__ == '__main__':
    motion = fit_motion(trajectories('cha-tor'))
    appearance = fit_appearance()
    out = ROOT.parent/'continuity.json'
    out.write_text(json.dumps(dict(motion=motion,appearance=appearance),allow_nan=False)+'\n')
    print('Staged',out)
