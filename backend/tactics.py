"""Rank candidate starts within one camera shot using small, data-only tree models."""
import json
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from math import dist
from pathlib import Path

MODEL = Path(__file__).resolve().parents[1] / "models" / "tactics.json"


@dataclass
class Candidate:
    kind: str
    actors: tuple
    start: int
    end: int
    features: dict


def context(frames, offense=None, basket=None):
    pos = [{p['id']:p['xy'] for p in f['players'] if p['xy'] and not p.get('estimated')}
           for f in frames]
    team = {p['id']:p['team'] for f in frames for p in f['players']}
    hands = [f.get('handler') for f in frames]
    if offense is None:
        votes = Counter(team[h] for h in hands if h in team)
        offense = votes.most_common(1)[0][0] if votes else None
    xs = [xy[0] for frame in pos for xy in frame.values()]
    side = basket or ('left' if sum(xs) < 47*len(xs) else 'right')
    return pos, team, hands, offense, (5.25 if side == 'left' else 88.75, 25)


def drives(frames, pos, team, hands, offense, rim):
    # Look ahead from the first move, before the ball handler reaches the paint.
    for i in range(len(frames)-6):
        a = hands[i]
        if a not in pos[i] or team[a] != offense:
            continue
        origin = pos[i][a]
        radius = dist(origin, rim)
        if not 12 <= radius <= 45:
            continue
        points = []
        direct = missing = 0
        for j in range(i, min(i+21, len(frames))):
            if j > i and frames[j]['t'] - frames[j-1]['t'] > .2:
                break
            if hands[j] not in (a, None):
                break
            seen = hands[j] == a and not frames[j].get('inferred')
            missing = 0 if seen else missing+1
            if missing > 3 or a not in pos[j]:
                break
            if points and dist(points[-1],pos[j][a]) > 5:
                break
            direct += seen
            points.append(pos[j][a])
        if direct < 4 or len(points) < 7:
            continue
        radii = [dist(p, rim) for p in points]
        end = min(range(len(points)), key=radii.__getitem__)
        gain = radius-radii[end]
        if gain < 5 or end < 4:
            continue
        before = pos[max(0, i-4)].get(a, origin)
        features = dict(radius=radius, gain=gain, closest=radii[end], duration=end,
                        control=direct, approach=dist(before,rim)-radius,
                        prior_speed=dist(before,origin), prior_touch=hands[max(0,i-4):i].count(a),
                        lateral=abs(origin[1]-25))
        for k in (4, 8, 12, 16):
            j = min(k, len(points)-1)
            features[f'gain{k}'] = radius-radii[j]
            features[f'move{k}'] = dist(origin, points[j])
        for k in (0, 6):
            features[f'def{k}'] = min((dist(points[k],xy) for p,xy in pos[i+k].items()
                                      if team[p] != offense), default=30)
        yield Candidate('drive', (a,), i, i+end, features)


def screens(frames, pos, team, hands, offense, rim):
    # A screen is anchored at the encounter. Its participants can be moving
    # before or after contact, especially on a roll or off-ball curl.
    for i in range(3, len(pos)-3):
        window = hands[i-3:i+4]
        if frames[i+3]['t']-frames[i-3]['t'] > 1 or not any(team.get(h)==offense for h in window):
            continue
        here, prior, after = pos[i], pos[i-3], pos[i+3]
        attackers = [p for p in here if team[p] == offense and p in prior and p in after]
        defenders = [p for p in here if team[p] != offense]
        for a in attackers:
            nearest = min((dist(here[a],here[d]) for d in defenders), default=30)
            if nearest > 6.5 or dist(here[a], rim) > 42:
                continue
            for b in attackers:
                if a == b or dist(here[a],here[b]) > 10:
                    continue
                runner = dist(prior[b],after[b])
                if runner < 1.5:
                    continue
                d = min(defenders, key=lambda p: dist(here[a],here[p])+dist(here[b],here[p]))
                features = dict(gap=dist(here[a],here[b]), before=dist(prior[a],prior[b]),
                                after=dist(after[a],after[b]), radius=dist(here[a],rim),
                                nearest=nearest, contact=dist(here[a],here[d]),
                                defender=dist(here[b],here[d]), runner=runner,
                                screener=dist(prior[a],after[a]), on_ball=window.count(b),
                                setting=window.count(a), next_touch=hands[i:i+9].count(b))
                for key, row in [('in',prior), ('out',after)]:
                    features[key+'_set'] = dist(row[a],here[a])
                    features[key+'_run'] = dist(row[b],here[b])
                    features[key+'_def'] = dist(row.get(d,here[d]),row[b])
                    features[key+'_close'] = dist(row.get(d,here[d]),row[a])
                yield Candidate('screen', (a,b), i, i+3, features)


@lru_cache(maxsize=1)
def models():
    return json.loads(MODEL.read_text())['models']


def margin(model, features):
    # Each nested node is [feature name, split, left, right]. Leaves already
    # include the learning rate. No Python objects are deserialized from disk.
    result = model['bias']
    for node in model['trees']:
        while isinstance(node, list):
            node = node[2] if features[node[0]] <= node[1] else node[3]
        result += node
    return result


def _short_finish(c, frames):
    # A clip ending mid-drive lacks the follow-through used by the model.
    # Require uninterrupted direct control and a rapid move into the lane.
    return (c.kind == 'drive' and c.end == len(frames)-1
            and frames[c.end]['t']-frames[c.start]['t'] <= 1
            and c.features['control'] == c.end-c.start+1
            and c.features['gain'] >= 10 and c.features['closest'] <= 10)


def peaks(ranked, frames, threshold):
    """Keep the strongest encounter per pair, including reversed role proposals."""
    accepted = []
    for value, c in sorted(ranked, key=lambda item: -item[0]):
        if value < threshold and not _short_finish(c,frames):
            continue
        if any(set(other.actors) == set(c.actors) and
               (abs(frames[c.start]['t']-frames[other.start]['t']) < 1.5 or
                max(c.start,other.start) <= min(c.end,other.end)) for other in accepted):
            continue
        accepted.append(c)
    return sorted(accepted, key=lambda c: c.start)
