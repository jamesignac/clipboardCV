"""Evaluate NBA motion and masked returns of manually checked sample players."""
import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import roc_auc_score

from backend.continuity import curve, similarity, uniform, velocity, weights
from backend.tracking import track
from backend.vision import jersey
from tools.sample_check import POINTS
from tools.train_continuity import trajectories


def movement(game):
    paths = trajectories(game)
    pars = weights()['motion']
    origin = paths[:,7]
    v = velocity(paths[:,4:8])
    print(game, len(paths), 'player windows, mean Euclidean error in feet')
    def error(d):
        return round(float(np.mean(np.linalg.norm(d,axis=-1))),3)
    for k in (4,8):
        delta = paths[:,7+k]-origin
        print(k/8,'s last / forecast',error(delta),error(delta-pars['forward'][k]*v))
    for k in (8,16,24):
        n = k+1
        delta = paths[:,7+n]-origin
        w = velocity(paths[:,7+n:11+n])
        s = np.arange(1,n)[:,None,None]/n
        residual = paths[:,8:7+n].transpose(1,0,2)-origin-s*delta
        print(k/8,'s linear / bridge',error(residual),error(residual-pars['curve'][n]*curve(delta,v,w,n,s)))


def sample():
    # Reference IDs mask detections only. Score against the hand-marked feet at both ends.
    root = Path('data/sample')
    frames = json.loads((root/'tracks.json').read_text())['frames']
    video = cv2.VideoCapture(str(root/'film.mp4'))
    labels = {}
    try:
        for i,f in enumerate(frames):
            ok,im = video.read()
            if not ok:
                raise ValueError('Sample film and tracks are out of sync')
            video.grab()
            video.grab()
            players = [p for p in f['players'] if p.get('box')]
            f['players'] = players
            for p in players:
                p['uniform'] = uniform(im,p['box'])
                p['color'] = jersey(im,p['box'])
                p['ref'] = p.pop('id')
            if i not in POINTS:
                continue
            feet = np.array([[(a+c)*640,d*720] for a,b,c,d in (p['box'] for p in players)])
            visible = [k for k,xy in enumerate(POINTS[i]) if xy]
            cost = np.array([np.linalg.norm(feet-POINTS[i][k],axis=1) for k in visible])
            labels[i] = {visible[r]:players[c] for r,c in zip(*linear_sum_assignment(cost)) if cost[r,c]<=45}
    finally:
        video.release()

    ranks, counts = [], Counter()
    for i,j in combinations(labels,2):
        if not 5 <= j-i <= 25 or i<4 or j+4>len(frames):
            continue
        ids = labels[i].keys() & labels[j].keys()
        for a in ids:
            for b in ids:
                if a//5 != b//5:
                    continue
                p,q = labels[i][a],labels[j][b]
                if p['uniform'] is not None and q['uniform'] is not None:
                    ranks.append((a==b,-np.linalg.norm(p['color']-q['color']),similarity(p['uniform'],q['uniform'])))
        for a,b in combinations(sorted(ids),2):
            if a//5 != b//5:
                continue
            hidden = {labels[i][k]['ref'] for k in (a,b)}
            if any(labels[i][k]['ref'] != labels[j][k]['ref'] for k in (a,b)):
                raise ValueError('Check sample reference ID continuity before masking')
            trial = [dict(f,players=[dict(p) for p in f['players'] if
                        not (i<t<j and p['ref'] in hidden)]) for t,f in enumerate(frames[i-4:j+5],i-4)]
            track(trial)
            before,after = [{p['ref']:p['id'] for p in f['players']} for f in (trial[4],trial[-5])]
            for ref in hidden:
                counts['correct' if ref in before and before[ref]==after.get(ref) else
                       'wrong' if after.get(ref) in before.values() else 'lost'] += 1
    truth,color,net = zip(*ranks)
    print('Manual same-team pairs',len(ranks),'AUC jersey / neural',roc_auc_score(truth,color),roc_auc_score(truth,net))
    print('Masked sample returns',dict(counts))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',choices=['sample','cha-tor','dal-mia'])
    args = parser.parse_args()
    if args.source == 'sample':
        sample()
    else:
        movement(args.source)
