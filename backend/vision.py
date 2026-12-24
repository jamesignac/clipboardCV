from functools import lru_cache
from math import dist
import subprocess

import cv2
import imageio_ffmpeg
import numpy as np
cv2.setNumThreads(1)

from . import court
from .detector import MODELS, CUDA, session, detect
from .tracking import track
from .continuity import uniform
from .shots import rim_ball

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


def scene_change(previous, current):
    # Pans can defeat optical flow without significantly changing the scene.
    if cv2.absdiff(previous,current).mean() <= 31:
        return False
    a,b = [cv2.calcHist([im],[0],None,[32],[0,256]) for im in (previous,current)]
    return cv2.compareHist(a,b,cv2.HISTCMP_BHATTACHARYYA) > .10


def recover_ball(net, image, balls):
    """Retry uncertain wide frames on two overlapping square crops on GPU."""
    h,w = image.shape[:2]
    if (w <= h or w > 2*h or any(b[2] >= .55 for b in balls)
            or CUDA not in net.get_providers()):
        return balls
    extra = []
    for left in (0,w-h):
        for kind, (a,b,c,d), confidence in detect(net,image[:,left:left+h]):
            if kind=='ball' and confidence >= .55 and (c-a)*h < .09*w and d-b < .16:
                extra.append([float((left+(a+c)*h/2)/w), float((b+d)/2), confidence])
    if not extra:
        return balls
    best = max(extra,key=lambda p:p[2])
    return [best] + [b for b in balls if dist(b[:2],best[:2]) > .02]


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
            if prev is not None and m is None and scene_change(prev,gray):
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
            detections = detect(detector,im)
            for kind,box,score in detections:
                a,b,c,d = map(float,box)
                if kind=='ball':
                    if c-a < .09 and d-b < .16:
                        balls.append([(a+c)/2,(b+d)/2,score])
                elif kind=='player' and .045 < d-b < .75 and c-a>.009:
                    players.append(dict(box=box.tolist(),color=jersey(im,box),score=score,
                                        uniform=uniform(im,box)))
            # Keep extra candidates until association so a weak match can
            # outlive a stronger duplicate or official.
            f = dict(t=n/24, shot=shot, players=players[:20], balls=recover_ball(detector,im,balls),
                     motion=None if m is None else m.tolist(), mapping=mapping if h is not None else 'unknown')
            near = rim_ball(detections,im.shape)
            if near is not None:
                f['rim_ball'] = near
            court.locate(f,h)
            frames.append(f)
            progress(round(5+88*(n+1)/total))
    finally:
        cap.release()
    if not frames:
        raise ValueError("No readable frames")
    return frames


def _stationary(frames, index, ball):
    """Reject recurring low-confidence scoreboard and rim detections."""
    if ball[2] >= .7:
        return False
    screen = scene = 0
    for step in (-1, 1):
        pos = ball[:2]
        for offset in range(1, 7):
            j = index + offset*step
            if not 0 <= j < len(frames) or frames[j]['shot'] != frames[index]['shot']:
                break
            m = frames[max(j, j-step)]['motion']
            if m is not None:
                pos = court.project(m if step > 0 else np.linalg.inv(m), [pos])[0]
            scene += any(dist(pos, b[:2]) < .015 for b in frames[j]['balls'])
            screen += any(dist(ball[:2], b[:2]) < .01 for b in frames[j]['balls'])
    return max(screen, scene) >= 4


def _in_flight(frames, i):
    if i == 0 or i == len(frames)-1:
        return False
    a, b, c = frames[i-1:i+2]
    if a['shot'] != c['shot'] or not (a['ball'] and b['ball'] and c['ball']):
        return False
    # A ball moving quickly through a player's silhouette is not a catch.
    u, v = np.diff([a['ball'], b['ball'], c['ball']], axis=0) * [1.78, 1]
    return min(np.linalg.norm(u), np.linalg.norm(v)) > .09 and u @ v > .007


def control(frames):
    last_ball = None
    last_seen = -10
    for i, f in enumerate(frames):
        if i-last_seen > 3 or not i or f['shot'] != frames[i-1]['shot']:
            last_ball = None
        candidates = []
        for b in f['balls']:
            nearby = last_ball and dist(last_ball, b[:2]) < .08
            if not nearby and _stationary(frames, i, b):
                continue
            # Require local support for uncertain observations. A logo or a
            # face far from the last ball should not cause a possession change.
            supported = any(
                dist(b[:2], other[:2]) < .09
                for j in range(max(0, i-2), min(len(frames), i+3))
                if j != i and frames[j]['shot'] == f['shot']
                for other in frames[j]['balls'])
            if b[2] >= .38 or (supported and (b[2] >= .28 or nearby)):
                candidates.append(b)
        def merit(b):
            return b[2] - (min(.5, 1.8*dist(last_ball, b[:2])) if last_ball else 0)
        best = max(candidates, key=merit, default=None)
        f['ball'] = best[:2] if best else None
        if best:
            last_ball, last_seen = f['ball'], i

    seen, last = -10, None
    for i, f in enumerate(frames):
        f.pop('balls', None)
        if not i or f['shot'] != frames[i-1]['shot']:
            seen, last = -10, None
        ball = f['ball']
        handler = None
        if ball and not _in_flight(frames, i):
            ranks = []
            for p in f['players']:
                if not p.get('box'):
                    continue
                a,b,c,d = p['box']
                dx = (ball[0]-(a+c)/2)*1.78
                dy = ball[1]-np.clip(ball[1], b+.23*(d-b), d-.12*(d-b))
                score = np.hypot(dx,dy)/(d-b) - .2*(p['id']==last)
                ranks.append((score, p['id']))
            if ranks and min(ranks)[0] < .56:
                _, handler = min(ranks)
                seen = i
        elif not ball and last is not None and i-seen <= 3:
            if any(p['id']==last for p in f['players']):
                handler = last
                f['inferred'] = True
        f['handler'] = last = handler

    # Bridge short, contradictory assignments between two directly observed
    # touches. Never extend a chain of inferred touches or fill a flying ball.
    for i, f in enumerate(frames):
        if f['handler'] is None or f.get('inferred'):
            continue
        for j in range(i+2, min(i+5, len(frames))):
            end = frames[j]
            if end['shot'] != f['shot'] or end['handler'] != f['handler'] or end.get('inferred'):
                continue
            if all(not _in_flight(frames, k) and
                   any(p['id']==f['handler'] for p in frames[k]['players']) for k in range(i+1,j)):
                for middle in frames[i+1:j]:
                    if middle['handler'] != f['handler']:
                        middle.update(handler=f['handler'], inferred=True)
            break
