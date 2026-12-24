"""Compare suggested events with BARD clip captions. Run from the repository root."""
import argparse
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from backend.actions import infer
from backend.pipeline import analyze
from tools.shot_check import cases
from tools.video_benchmark import BARD, CASES, ROOT, download


def labels(text):
    """Infer rebound side by comparing jersey colors with the preceding missed shot."""
    result = set()
    shooter = None
    for line in text.splitlines():
        match = re.search(r'jersey_color (\w+) made a (.+)',line)
        if not match:
            continue
        color,action = match.groups()
        if 'PT Shot' in action:
            shooter = color if 'result was miss' in action else None
        elif action.startswith('Rebound') and shooter:
            result.add('offensive' if color == shooter else 'defensive')
            shooter = None
        elif action.startswith('Block'):
            result.add('block')
        elif action.startswith('Steal'):
            result.add('steal')
    return result


def captions():
    download(ROOT/'captions.json',BARD+'captions/caption.json')
    return {r['video']:r['conversations'][-1]['value']
            for r in json.loads((ROOT/'captions.json').read_text(encoding='utf8'))}


def validation():
    """Five clips per game, excluding the games in both diagnostic sets."""
    texts = captions()
    known = {case['steal'].split('/')[0] for case in CASES}
    games = sorted({name.split('/')[0] for name in texts} - known)[12:18]
    names = []
    for game in games:
        rows = {name:labels(txt) for name,txt in texts.items() if name.startswith(game+'/')}
        for target in ['block','offensive','defensive','steal',None]:
            names.append(next(name for name,tags in rows.items() if name not in names and
                (('result was made' in texts[name] and not tags) if target is None else
                 target in tags and (target=='block' or len(tags)==1))))
    return [(name,labels(texts[name])) for name in names]


def clips(development):
    texts = captions()
    names = [path for path,_ in cases(development)]
    games = list(dict.fromkeys(path.split('/')[0] for path in names))
    for game in games[:5 if development else 8]:
        for target in ('block','offensive'):
            names.append(next(path for path,text in texts.items() if path.startswith(game+'/')
                              and path not in names and target in labels(text)
                              and (target=='block' or 'Block' not in text)))
    return [(path,labels(texts[path])) for path in names]


def folder(name):
    return ROOT/'shot-check'/Path(name).with_suffix('')


def prepare(records):
    missing = [name for name,_ in records if not (folder(name)/'tracks.json').exists()]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for name in pool.map(fetch,missing):
            target = folder(name)
            target.mkdir(parents=True,exist_ok=True)
            analyze(target,lambda _:None,threading.Event(),source=ROOT/name)
            print('Processed',name,flush=True)


def fetch(name):
    download(ROOT/name,BARD+name)
    return name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--development',action='store_true',help='Check development games')
    group.add_argument('--validation',action='store_true',help='Check six separate games')
    args = parser.parse_args()
    records = validation() if args.validation else clips(args.development)
    prepare(records)
    truth, predictions = [], []
    for name,expected in records:
        fs = json.loads((folder(name)/'tracks.json').read_text())['frames']
        events = [e for e in infer(fs) if e['kind'] in ('block','rebound','steal')]
        found = [(e.get('side',e['kind']),e['start'],e['actors']) for e in events]
        truth.append(expected)
        predictions.append({label for label,_,_ in found})
        print(name,sorted(expected),found)
    print('Event / labeled clips / matching clips / extra clips')
    for label in ('offensive','defensive','steal','block'):
        labeled = {i for i,record in enumerate(truth) if label in record}
        detected = {i for i,record in enumerate(predictions) if label in record}
        print(label,len(labeled),len(labeled & detected),len(detected-labeled))


if __name__ == '__main__':
    main()
