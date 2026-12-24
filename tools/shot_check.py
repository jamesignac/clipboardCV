"""Opt-in BARD clip-level shot check. Run from the repo root with CUDA."""
import argparse
import json
import threading
from collections import Counter, defaultdict
from pathlib import Path

from backend.pipeline import analyze
from backend.shots import attempts
from tools.video_benchmark import BARD, CASES, ROOT, download


def cases(development=False):
    download(ROOT/'captions.json', BARD+'captions/caption.json')
    games_by_path = defaultdict(dict)
    for row in json.loads((ROOT/'captions.json').read_text(encoding='utf8')):
        path = row['video']
        games_by_path[Path(path).parent][path] = row['conversations'][-1]['value']
    known = {Path(case['steal']).parent for case in CASES}
    games = ([Path(c['steal']).parent for c in CASES[12:20]] if development else
             sorted(games_by_path.keys() - known)[:12])
    for i,game in enumerate(games):
        clips = games_by_path[game]
        control = (CASES[i+12]['steal'] if development else
                   next(path for path,text in clips.items() if 'Steal' in text and 'Shot' not in text))
        for label,expected in [('miss','missed'),('made','made')]:
            tag = ('3PT','2PT')[i%2]+' Shot which result was '+label
            name = next(path for path,text in clips.items() if path != control
                        and text.count('Shot') == 1 and tag in text)
            yield name,expected
        if 'Shot' not in clips[control]:
            yield control,'none'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refresh', action='store_true', help='Recompute cached tracks')
    parser.add_argument('--development', action='store_true', help='Use the older eight games')
    args = parser.parse_args()
    counts = Counter()
    for name,expected in cases(args.development):
        folder = ROOT/'shot-check'/Path(name).with_suffix('')
        tracks = folder/'tracks.json'
        if args.refresh or not tracks.exists():
            download(ROOT/name, BARD+name)
            folder.mkdir(parents=True,exist_ok=True)
            doc = analyze(folder,lambda _:None,threading.Event(),source=ROOT/name)
        else:
            doc = json.loads(tracks.read_text())
        events = attempts(doc['frames'])
        predicted = (events[0]['outcome'] if len(events)==1 else
                     'multiple' if events else 'none')
        counts[expected,predicted] += 1
        print(name,expected,[(e['contact'],e['outcome']) for e in events],flush=True)
    print('Caption / prediction / clips')
    for (expected,predicted),n in sorted(counts.items()):
        print(expected,predicted,n)
    labels = ('made','missed')
    positives = sum(n for (truth,_),n in counts.items() if truth in labels)
    correct = sum(counts[label,label] for label in labels)
    called = sum(counts[t,p] for t in labels for p in labels)
    unknown = sum(counts[t,'unknown'] for t in labels)
    controls = sum(counts.values())-positives
    print(f'Single attempt detected in {called+unknown}/{positives} shot clips')
    print(f'Correct outcome in {correct}/{called} decided clips and {correct}/{positives} shot clips overall')
    print(f'Alerts in {controls-counts["none","none"]}/{controls} clips without a shot label')


if __name__ == '__main__':
    main()
