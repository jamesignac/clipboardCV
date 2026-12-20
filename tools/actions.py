"""Index labeled actions and fit an exchange-distance split with two training games."""
import csv
import gzip
import io
import json
import math
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from tools.fetch import DATA, GAMES


FIELDS = {
    'passes': ('pass','passerId','receiverId'),
    'picks': ('screen','screenerId','ballhandlerId'),
    'off_ball_screens': ('screen','screenerId','cutterId'),
    'drives': ('drive','ballhandlerId'),
    'handoffs': ('handoff','setterId','receiverId')
}


def skill(game):
    doc = json.loads((DATA / f'{game}.json').read_text())
    for source, (kind,*players) in FIELDS.items():
        for event in doc[source]:
            t = event.get('frame',event.get('startFrame'))
            yield dict(game=game, chance=event['chanceId'], kind=kind, source=source, start=t, end=event.get('endFrame',t),
                       actors=[event.get(k) for k in players], complete=event.get('complete',True))


def nba():
    with zipfile.ZipFile(DATA / 'cut-labels.zip') as z:
        for filename in z.namelist():
            if not filename.endswith('.csv'):
                continue
            active = {}
            with z.open(filename) as raw:
                for row in csv.DictReader(io.TextIOWrapper(raw)):
                    for player, tag in list(row.items())[1:6]:
                        if player in active and tag != active[player]['source']:
                            yield active.pop(player)
                        if tag.startswith('CUT') or tag=='DRIVE':
                            t = int(float(next(iter(row.values()))))
                            active.setdefault(player,dict(game=filename[:10],sequence=filename,
                                actors=[int(float(player))],kind='drive' if tag=='DRIVE' else 'cut',
                                source=tag,start=t))['end']=t
            yield from active.values()


def transfers(rows):
    """Label each completed pass once, including those also tagged as handoffs."""
    passes = [dict(e) for e in rows if e['kind'] == 'pass' and e['complete']]
    for h in rows:
        if h['kind'] != 'handoff':
            continue
        # Same directed pair within half a second at 25 Hz. Use the pass
        # midpoint for both classes so labels cannot affect feature timing.
        candidates = [p for p in passes if p['actors'] == h['actors'] and
                      p.get('chance') == h.get('chance') and
                      p['start'] - 12 <= h['start'] <= p['end'] + 12]
        if candidates:
            nearest = min(candidates, key=lambda p: abs(p['end'] - h['start']))
            nearest['kind'] = 'handoff'
    return passes


def exchanges(game, rows):
    events = defaultdict(list)
    for e in rows:
        if e['kind'] in ('pass','handoff') and e['complete']:
            events[(e['start']+e['end'])//2].append(e)
    with gzip.open(DATA / f'{game}.gz') as raw:
        # Period breaks leave gaps in frameIdx. Line numbers drift after Q1.
        for line in raw:
            f = json.loads(line)
            pending = events.pop(f['frameIdx'], [])
            if not pending:
                continue
            pos = {p['playerId']:p['xyz'][:2] for p in f['homePlayers']+f['awayPlayers']
                   if p.get('playerId') is not None and p.get('xyz')}
            for e in pending:
                a,b=e['actors']
                if a in pos and b in pos and a!=b:
                    yield math.dist(pos[a],pos[b]), e['kind']=='handoff'


def f1(rows,threshold):
    tp=sum(x<=threshold and y for x,y in rows)
    return 2*tp/max(1,sum(x<=threshold for x,_ in rows)+sum(y for _,y in rows))


if __name__ == '__main__':
    train, test = [], []
    with (DATA / 'labels.jsonl').open('w') as out:
        for game in GAMES:
            rows=list(skill(game))
            print(game,Counter(e['source'] for e in rows))
            for e in rows:
                print(json.dumps(e),file=out)
            labeled = transfers(rows)
            linked = list(exchanges(game,labeled))
            print(game, 'linked', len(linked), 'missing', len(labeled)-len(linked),
                  'matched handoffs', sum(e['kind']=='handoff' for e in labeled))
            (train if game!=GAMES[-1] else test).extend(linked)
        rows=list(nba())
        print('NBA',Counter(e['source'] for e in rows))
        for e in rows:
            print(json.dumps(e),file=out)
    if not train or not test:
        raise ValueError('No linked exchange data')
    best=max([i/4 for i in range(8,37)],key=lambda t:f1(train,t))
    report=dict(handoff_feet=best,train_count=len(train),test_count=len(test),
                test_game=GAMES[-1],test_handoffs=sum(y for _,y in test),
                baseline_f1_at_5ft=round(f1(test,5),3),
                conditional_handoff_f1=round(f1(test,best),3))
    print(report)
    # Evaluate a candidate without automatically changing the running API.
    (DATA / 'exchange-report.json').write_text(json.dumps(report,indent=2)+'\n')
