"""Opt-in evaluation on BARD film and E-BARD manual annotations. See HANDOFF.md."""
import argparse
import json
import threading
import zipfile
from collections import defaultdict
from math import dist
from pathlib import Path

import cv2
import numpy as np

from backend import vision
from backend.detector import CUDA, detect
from backend.pipeline import analyze
from tools.fetch import DATA, download

ROOT = DATA / "bard"
CASES = json.loads(Path(__file__).with_name("bard_cases.json").read_text())
SOURCE = "https://huggingface.co/datasets/GabrieleGiudici/"
BARD = SOURCE+"BARD/resolve/d98a075d42c46518cf5b3c7255cb4c6d207adeef/"
EBARD = SOURCE+"E-BARD-detection/resolve/00563215490c9a9642797b1495ea178535b3f59c/"


def fetch(cases):
    if any('assist' in c for c in cases):
        download(ROOT/"all.zip", EBARD+"all.zip")
    download(ROOT/"captions.json", BARD+"captions/caption.json")
    captions = {row["video"]:row["conversations"][-1]["value"]
                for row in json.loads((ROOT/"captions.json").read_text(encoding="utf8"))}
    for case in cases:
        for key, tag in (("steal","Steal"), ("assist","assisted")):
            if key not in case:
                continue
            name = case[key]
            if tag not in captions[name]:
                raise ValueError(f"Unexpected reference for {name}")
            download(ROOT/name, BARD+name)


def ball_hit(point, boxes, w, h):
    if point is None:
        return False
    pixel = (point[0]*w, point[1]*h)
    return any(dist(pixel,(x+width/2,y+height/2)) <= max(width,height)/2
               for x,y,width,height in boxes)


def images(cases):
    # The archive splits frames from the same games across folders. Regroup
    # them by game and evaluate baseline and recovery on identical pixels.
    games = {case['steal'].split('/')[0] for case in cases}
    net = vision.network('players')
    if CUDA not in net.get_providers():
        raise RuntimeError("This comparison requires CUDA crop recovery")
    counts = {key:dict(matched=0,predicted=0) for key in ('original','recovery')}
    total = labeled = 0
    with zipfile.ZipFile(ROOT/'all.zip') as archive:
        for split in ('train','valid','test'):
            prefix = f'coco/{split}/'
            data = json.loads(archive.read(prefix+'_annotations.coco.json'))
            boxes = defaultdict(list)
            for item in data['annotations']:
                if item['category_id']==0:
                    boxes[item['image_id']].append(item['bbox'])
            for im in data['images']:
                if im['file_name'].split('_')[0] not in games:
                    continue
                frame = cv2.imdecode(np.frombuffer(archive.read(prefix+im['file_name']),np.uint8),1)
                h,w = frame.shape[:2]
                truth = boxes[im['id']]
                total += 1
                labeled += bool(truth)
                balls = [[float((a+c)/2),float((b+d)/2),s]
                         for k,(a,b,c,d),s in detect(net,frame)
                         if k=='ball' and c-a<.09 and d-b<.16]
                recovered = vision.recover_ball(net,frame,balls)
                for key, candidates in [('original',balls),('recovery',recovered)]:
                    best = max(candidates,key=lambda b:b[2],default=None)
                    if best and best[2] >= .38:
                        counts[key]['predicted'] += 1
                        counts[key]['matched'] += ball_hit(best,truth,w,h)
    if total != len(games)*30:
        raise ValueError(f"Expected 30 frames per game, got {total} total")
    return dict(frames=total, labeled=labeled, **counts)


def switches(frames):
    return [b['t'] for a,b in zip(frames,frames[1:])
            if a['shot']==b['shot'] and a.get('offense') is not None
            and b.get('offense') is not None and a['offense']!=b['offense']]


def residuals(matrix, marks):
    errors = []
    if matrix is not None:
        for u,v,x,y in marks:
            q = np.asarray(matrix) @ [u/800,v/450,1]
            if abs(q[2])>1e-8:
                errors.append(float(np.linalg.norm(q[:2]/q[2]-[x,y])))
    return errors


def videos(cases, run, *, cached=False):
    records, errors = [], []
    for case in cases:
        for kind in ('steal','assist'):
            if kind not in case:
                continue
            name = case[kind]
            folder = ROOT/run/Path(name).with_suffix('')
            if cached:
                doc = json.loads((folder/'tracks.json').read_text())
            else:
                folder.mkdir(parents=True,exist_ok=True)
                doc = analyze(folder,lambda _:None,threading.Event(),source=ROOT/name)
            fs = doc['frames']
            if len(fs)<=32 or fs[32]['t']!=4:
                raise ValueError(f"Missing calibration timestamp for {name}")
            if kind=='assist':
                errors.extend(residuals(fs[32]['matrix'],case['court']))
            flips = switches(fs)
            target = case['switch_s'] if kind=='steal' else None
            transfers = [e['start'] for e in doc['events'] if e['kind'] in ('pass','handoff')]
            assist = case.get('pass_s') if kind=='assist' else None
            record = dict(name=name,kind=kind,frames=len(fs),
                          mapped=sum(f['matrix'] is not None for f in fs),
                          ball_visible=sum(f['ball'] is not None for f in fs),
                          switches=flips, reference=target,
                          timed_match=None if target is None else any(abs(t-target)<=1 for t in flips),
                          pass_match=None if assist is None else any(abs(t-assist)<=.75 for t in transfers),
                          transfers=len(transfers))
            records.append(record)
            print(name,record['frames'],flush=True)
    return dict(frames=sum(r['frames'] for r in records), mapped=sum(r['mapped'] for r in records),
                ball_visible=sum(r['ball_visible'] for r in records),
                landmarks=sum(len(c.get('court',[])) for c in cases), projected=len(errors),
                median_ft=round(float(np.median(errors)),3) if errors else None,
                max_ft=round(max(errors),3) if errors else None,
                steal_clips_with_switch=sum(bool(r['switches']) for r in records if r['kind']=='steal'),
                timed_matches=sum(r['timed_match'] is True for r in records),
                timed_references=sum(r['reference'] is not None for r in records),
                pass_matches=sum(r['pass_match'] is True for r in records),
                pass_references=sum(r['pass_match'] is not None for r in records),
                assisted_clips_with_transfer=sum(r['transfers']>0 for r in records if r['kind']=='assist'),
                clips=records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('task',choices=['fetch','images','videos'])
    parser.add_argument('--split', choices=['dev','test','confirm'], default='test')
    args = parser.parse_args()
    cases = {'dev':CASES[:4], 'test':CASES[4:12], 'confirm':CASES[12:]}[args.split]
    if args.task=='fetch':
        fetch(cases)
    elif args.task=='images' and args.split=='confirm':
        parser.error('The confirmation set only evaluates video.')
    else:
        report = images(cases) if args.task=='images' else videos(cases,'current')
        (ROOT/f'{args.task}-{args.split}.json').write_text(json.dumps(report,indent=2)+'\n')
        print({k:v for k,v in report.items() if k!='clips'})
