"""Evaluate action rules given SkillCorner tracking and touches, not detector output."""
import gzip
import json
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from backend.actions import infer
from tools.actions import skill, transfers
from tools.fetch import DATA, GAMES


def score(predictions, targets):
    """Maximize one-to-one event matches within 0.5 s, then minimize onset error."""
    results = {}
    for kind in ('pass', 'handoff', 'screen', 'drive'):
        def group(events):
            out = defaultdict(list)
            for e in events:
                if e['kind'] == kind:
                    out[e['chance']].append(e)
            return out
        actual, predicted = group(targets), group(predictions)
        n = sum(map(len, actual.values()))
        m = sum(map(len, predicted.values()))
        hits = actors = 0
        for chance in actual.keys() & predicted.keys():
            a, b = actual[chance], predicted[chance]
            errors = np.array([[abs(x['start']-y['start']) for y in b] for x in a])
            rows, cols = linear_sum_assignment(np.where(errors <= .5, errors, len(a)+1))
            for i, j in zip(rows, cols):
                if errors[i, j] <= .5:
                    hits += 1
                    actors += a[i]['actors'] == b[j]['actors']
        results[kind] = dict(labels=n, predictions=m, matched=hits, with_actors=actors,
                             precision=round(hits/max(m, 1), 3), recall=round(hits/max(n, 1), 3))
    return results


def evaluate(game):
    data = json.loads((DATA / f'{game}.json').read_text())
    chances = {c['id']:c for c in data['chances'] if c['usable']}
    touches = defaultdict(list)
    for touch in data['touches']:
        touches[touch['chanceId']].append(touch)
    # Resample at the pipeline cadence. Period gaps invalidate line-number joins.
    lookup = defaultdict(list)
    for key, chance in chances.items():
        start, end = chance['startFrame'], chance['endFrame']
        for k in range((end-start)*8//25 + 1):
            lookup[start + round(k*25/8)].append(key)
    sequences = defaultdict(list)
    with gzip.open(DATA / f'{game}.gz') as raw:
        for line in raw:
            f = json.loads(line)
            i = f['frameIdx']
            for key in lookup.get(i, ()):
                chance = chances[key]
                players = []
                for p in f['homePlayers'] + f['awayPlayers']:
                    pid = p.get('playerId')
                    if pid is None or not p.get('xyz'):
                        continue
                    x, y = p['xyz'][:2]
                    players.append(dict(id=pid, team=int(pid not in chance['offPlayerIds']),
                                        xy=[47+x, 25-y], estimated=not p['isDetected']))
                handler = next((t['playerId'] for t in touches[key]
                                if t['startFrame'] <= i <= t['endFrame']), None)
                sequences[key].append(dict(t=i/25, shot=0, players=players, handler=handler))
    predictions = [dict(event, chance=key) for key, frames in sequences.items()
                   for event in infer(frames, offense=0)]
    labels = list(skill(game))
    targets = transfers(labels) + [e for e in labels if e['kind'] in ('screen', 'drive')]
    targets = [dict(e, start=e['start']/25) for e in targets if e['chance'] in chances]
    return dict(game=game, usable_chances=len(chances), sampled_chances=len(sequences),
                cuts_without_reference=sum(p['kind']=='cut' for p in predictions),
                events=score(predictions, targets))


if __name__ == '__main__':
    report = json.dumps(evaluate(GAMES[-1]), indent=2)
    print(report)
    (DATA / 'action-evaluation.json').write_text(report+'\n')
