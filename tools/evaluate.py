"""Evaluate action rules given SkillCorner tracking and touches, not detector output."""
import argparse
import gzip
import json
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from backend.actions import infer
from tools.actions import skill, transfers
from tools.fetch import DATA, GAMES, TEST, VALIDATION


def aggregate(reports):
    results = {}
    for kind in ('pass', 'handoff', 'screen', 'drive'):
        n, m, hits, actors = (sum(r[kind][k] for r in reports)
                              for k in ('labels', 'predictions', 'matched', 'with_actors'))
        results[kind] = dict(labels=n, predictions=m, matched=hits, with_actors=actors,
                             precision=round(hits/max(m, 1), 3), recall=round(hits/max(n, 1), 3),
                             f1=round(2*hits/max(m+n, 1), 3),
                             actor_f1=round(2*actors/max(m+n, 1), 3))
    return results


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
        results[kind] = dict(labels=n, predictions=m, matched=hits, with_actors=actors)
    return aggregate([results])


def load_game(game):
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
    labels = list(skill(game))
    targets = transfers(labels) + [e for e in labels if e['kind'] in ('screen', 'drive')]
    targets = [dict(e, start=e['start']/25) for e in targets if e['chance'] in chances]
    return sequences, targets, len(chances)


def evaluate(game):
    sequences, targets, count = load_game(game)
    predictions = [dict(event, chance=key) for key, frames in sequences.items()
                   for event in infer(frames, offense=0)]
    return dict(game=game, usable_chances=count, sampled_chances=len(sequences),
                cuts_without_reference=sum(p['kind']=='cut' for p in predictions),
                events=score(predictions, targets))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', choices=['original', 'validation', 'test'], default='original')
    split = parser.parse_args().split
    if split == 'original':
        result = evaluate(GAMES[-1])
    else:
        games = [evaluate(g) for g in (TEST if split == 'test' else VALIDATION)]
        result = dict(games=games, events=aggregate([g['events'] for g in games]))
    report = json.dumps(result, indent=2)
    print(report)
    suffix = '' if split == 'original' else '-'+split
    (DATA / f'action-evaluation{suffix}.json').write_text(report+'\n')
