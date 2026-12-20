from collections import defaultdict
from functools import lru_cache
from math import dist
import subprocess

import cv2
import imageio_ffmpeg
import numpy as np
cv2.setNumThreads(1)
from scipy.optimize import linear_sum_assignment
from scipy.cluster.vq import kmeans2

from . import court
from .detector import MODELS, session, detect

FPS = 8


@lru_cache(maxsize=2)
def network(name):
    path = MODELS / (name + ".onnx")
    if not path.exists():
        raise ValueError("Missing model. Run python -m tools.fetch models")
    return session(str(path))


def normalize(source, output):
    # Decode a single local media file, produce a silent, browser-seekable timeline.
    proc = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-v','error','-nostdin',
        '-threads','1','-filter_threads','1','-protocol_whitelist','file', '-format_whitelist','mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi',
        '-i',str(source),'-map','0:v:0','-an','-sn','-dn','-t','60',
        '-vf',"scale=1280:720:force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1,fps=24",
        '-c:v','libx264','-threads','1','-preset','veryfast','-pix_fmt','yuv420p','-g','24','-movflags','+faststart',
        '-y',str(output)],capture_output=True,timeout=120)
    if proc.returncode:
        raise ValueError('Cannot read this video. Try an MP4, MOV, AVI or WebM clip.')


def jersey(frame, box):
    a,b,c,d = box
    w,h = c-a,d-b
    torso = np.array([a+.23*w,b+.22*h,c-.23*w,b+.51*h])
    x,y,r,s = (torso * np.tile(frame.shape[1::-1],2)).astype(int)
    patch = frame[y:s,x:r]
    return np.median(patch.reshape(-1,3),0) if patch.size else np.zeros(3)


def extract(video, progress):
    cap = cv2.VideoCapture(str(video))
    total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    detector = network('adapted' if (MODELS/'adapted.onnx').is_file() else 'players')
    calibrator = network('court')
    frames, prev, last_h, age, shot = [], None, None, 0, 0
    try:
        for n in range(total):
            if not cap.grab():
                break
            if n%3:
                continue
            success, im = cap.retrieve()
            if not success:
                break
            small = cv2.resize(im,(640,360))
            gray = cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
            m = court.motion(prev,gray,frames[-1]['players'] if frames else [])
            if prev is not None and m is None and cv2.absdiff(gray,prev).mean()>31:
                shot += 1
                last_h = None
            if m is None and prev is not None and cv2.absdiff(gray,prev).mean()<4:
                m = np.eye(3)
            prev = gray
            h = last_h @ np.linalg.inv(m) if last_h is not None and m is not None else None
            age += 1
            mapping = 'flow'
            if h is None or age>=4:
                fresh = court.landmarks(calibrator,im)
                if fresh is not None:
                    h, age, mapping = fresh, 0, 'auto'
                elif age > FPS:
                    h = None
            last_h = h
            players, balls = [], []
            for kind,box,score in detect(detector,im):
                a,b,c,d = map(float,box)
                if kind=='ball':
                    if c-a < .09 and d-b < .16:
                        balls.append([(a+c)/2,(b+d)/2,score])
                elif .045 < d-b < .75 and c-a>.009:
                    players.append(dict(box=box.tolist(),color=jersey(im,box),score=score))
            f = dict(t=n/24, shot=shot, players=players[:10], balls=balls,
                     motion=None if m is None else m.tolist(), mapping=mapping if h is not None else 'unknown')
            court.locate(f,h)
            frames.append(f)
            progress(round(5+88*(n+1)/total))
    finally:
        cap.release()
    if not frames:
        raise ValueError("No readable frames")
    return frames


def center(p):
    a,b,c,d=p['box']
    return np.array([(a+c)/2,(b+d)/2])


def track(frames):
    observations = [p for f in frames for p in f['players']]
    if not observations:
        return
    samples = np.stack([p['color'] for p in observations])
    if len(observations)>1 and np.std(samples,axis=0).max()>4:
        centers, labels = kmeans2(samples,2,minit='++',seed=2,iter=20)
        labels = labels ^ int(centers[0].mean()<centers[1].mean())
    else:
        labels = np.zeros(len(samples))
    for p,team in zip(observations,labels):
        p['team'] = int(team)
    active, history = {}, defaultdict(list)
    counter = 0
    for index,f in enumerate(frames):
        players = f['players']
        active = {i:t for i,t in active.items() if index-t['index']<=5 and f['shot']==t['shot']}
        ids = list(active)
        cost = np.full((len(ids),len(players)),100.)
        for row,tid in enumerate(ids):
            tr = active[tid]
            if f['motion']:
                tr['pos'] = court.project(f['motion'],[tr['pos']])[0]
            tr['pos'] += tr['velocity']
            for col,p in enumerate(players):
                delta = (center(p)-tr['pos'])*[1.7,1]
                appearance = dist(p['color'],tr['color'])/255
                gap = index-tr['index']
                if np.linalg.norm(delta) < .12+.04*gap:
                    cost[row,col] = np.linalg.norm(delta)+.12*appearance+.012*(gap-1)
        for r,c in zip(*linear_sum_assignment(cost)):
            if cost[r,c] < .22:
                players[c]['id']=ids[r]
        for p in players:
            if 'id' not in p:
                counter += 1
                p['id']=counter
            tid = p['id']
            pos = center(p)
            color = p.pop('color')
            speed = np.zeros(2)
            if tid in active:
                old = active[tid]
                gap = index-old['index']
                speed = old['velocity'] + .4*(pos-old['pos'])/gap
                color = .75*old['color']+.25*color
            active[tid] = dict(pos=pos,velocity=speed,index=index,color=color,shot=f['shot'])
            history[tid].append((index,p))
    for tracklets in history.values():
        team = int(np.mean([p['team'] for _,p in tracklets])>.5)
        for i,p in tracklets:
            p['team']=team
        for (i,p),(j,q) in zip(tracklets,tracklets[1:]):
            if j-i in (2,3) and p['xy'] and q['xy'] and dist(p['xy'],q['xy'])<10:
                for k in range(i+1,j):
                    if frames[k]['matrix'] and len(frames[k]['players'])<10:
                        xy = np.array(p['xy'])+(np.array(q['xy'])-p['xy'])*(k-i)/(j-i)
                        frames[k]['players'].append(dict(team=team,id=p['id'],xy=xy.tolist(),estimated=True))


def control(frames):
    """Conservative ball association. Handler proximity is evaluated in image space."""
    last = last_ball = None
    seen = -10
    for i,f in enumerate(frames):
        if not i or f['shot'] != frames[i-1]['shot']:
            last = last_ball = None
            seen = -10
        balls=f.pop('balls',[])
        def merit(b):
            return b[2] - (.5*min(.6,dist(last_ball,b[:2])) if last_ball and i-seen<=2 else 0)
        ball = max(balls,key=merit) if balls else None
        f['ball'] = ball[:2] if ball else None
        handler = None
        if ball:
            last_ball=ball[:2]
            ranks=[]
            for p in f['players']:
                if not p.get('box'):
                    continue
                a,b,c,d=p['box']
                dx = (ball[0]-(a+c)/2)*1.78
                dy = ball[1]-np.clip(ball[1],b+.23*(d-b),d-.12*(d-b))
                score = np.hypot(dx,dy)/(d-b) - .15*(p['id']==last)
                ranks.append((score,p['id']))
            if ranks and min(ranks)[0]<.56:
                _,handler=min(ranks)
                seen=i
        if handler is None and not ball and i-seen<=3 and any(p['id']==last for p in f['players']):
            handler=last
            f['inferred']=True
        f['handler']=handler
        last=handler
    for i in range(1,len(frames)-1):
        a,b,c=frames[i-1:i+2]
        if a['shot']==c['shot'] and a['handler'] and a['handler']==c['handler']!=b['handler']:
            if any(p['id']==a['handler'] for p in b['players']):
                b['handler']=a['handler']
                b['inferred']=True
