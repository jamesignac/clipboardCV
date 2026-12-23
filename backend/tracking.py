"""Associate detections within one camera shot, never across a cut."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from math import dist

import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.optimize import linear_sum_assignment

from . import court


def _team_centers(players):
    samples = np.array([p['color'] for p in players], dtype=float)
    if len(samples) < 2 or samples.std(axis=0).max() < 4:
        return np.repeat(samples.mean(axis=0, keepdims=True), 2, axis=0)
    centers, labels = kmeans2(samples, 2, minit='++', seed=2, iter=20)
    # Bright floor pixels can form a small cluster while two dark uniforms
    # collapse into one. Retry with greater weight on hue differences.
    if len(samples) >= 40 and min(labels.mean(),1-labels.mean()) < .25:
        chroma = samples - samples.mean(axis=1, keepdims=True)
        _, retry = kmeans2(samples + .8*chroma, 2, minit='++', seed=2, iter=20)
        if .3 <= retry.mean() <= .7:
            centers = np.array([np.median(samples[retry==i],axis=0) for i in (0,1)])
    return centers[np.argsort(-centers.mean(axis=1))]


def _team(color, centers):
    return int(dist(color, centers[1]) < dist(color, centers[0]))


def _center(p):
    a, b, c, d = p['box']
    return np.array([(a+c)/2, (b+d)/2])


@dataclass
class Track:
    index: int
    position: np.ndarray
    velocity: np.ndarray
    color: np.ndarray
    height: float
    xy: list | None
    team: int

    def predict(self, motion, gap):
        if motion is not None:
            self.position = court.project(motion, [self.position])[0].astype(float)
        # A stale velocity must not extrapolate indefinitely through occlusion.
        if gap > 1:
            self.velocity *= .65
        self.position += self.velocity

    def cost(self, p, gap, check_court=True):
        delta = (_center(p) - self.position) * [1.78, 1]
        distance = np.linalg.norm(delta)
        height = p['box'][3] - p['box'][1]
        scale = max(.08, (self.height + height) / 2)
        if distance > scale * min(1.15, .55 + .12*gap):
            return 10.
        if check_court and self.xy and p['xy'] and dist(self.xy, p['xy']) > 4 + 3.5*gap:
            return 10.
        appearance = dist(p['color'], self.color) / 255
        if appearance > .32 and p['team'] != self.team:
            if gap >= 4 and appearance > .45:
                return 10.
            appearance += .3
        uncertainty = min(2.4, 1 + .32*(gap-1))
        return (distance/(scale*uncertainty) + .7*appearance + .24*abs(height-self.height)/scale
                + .025*(gap-1) + .13*(1-p['score']))


def _associate(active, players, index, check_court=True):
    if not active or not players:
        return {}
    ids = list(active)
    # Give every track an unmatched option. A bad row must never force a
    # plausible match out of the global assignment.
    unmatched = .95
    costs = np.full((len(ids), len(players) + len(ids)), unmatched)
    for row, tid in enumerate(ids):
        tr = active[tid]
        for col, p in enumerate(players):
            costs[row, col] = tr.cost(p, index - tr.index, check_court)
    rows, cols = linear_sum_assignment(costs)
    return {int(c): ids[r] for r, c in zip(rows, cols) if c < len(players) and costs[r,c] < unmatched}


def _resolve_crossings(frames, history):
    """Reverse an exchange only when both jerseys change after an overlap."""
    def consensus(rows):
        votes = [p['team'] for _, p in rows]
        if len(votes) >= 4 and max(votes.count(0), votes.count(1)) >= .8*len(votes):
            return int(sum(votes) > len(votes)/2)

    for i, frame in enumerate(frames):
        for a, b in combinations(frame['players'], 2):
            x, y, r, s = a['box']
            u, v, w, z = b['box']
            if min(r, w) <= max(x, u) or min(s, z)-max(y, v) < .4*min(s-y, z-v):
                continue
            first, second = a['id'], b['id']
            head, tail = [], []
            for tid in (first, second):
                rows = history[tid]
                head.append([row for row in rows if row[0] < i])
                tail.append(rows[len(head[-1]):])
            before = [consensus(h[-16:]) for h in head]
            if None in before or before[0] == before[1]:
                continue
            after = [consensus(t[:4]) for t in tail]
            if after != before[::-1]:
                continue
            for tid, start, end in zip((first, second), head, reversed(tail)):
                history[tid] = start + end
                for _, p in end:
                    p['id'] = tid


def _lineup_teams(frames, history):
    """Use repeated full lineups only to break a weak, isolated jersey vote."""
    votes = {tid: sum(p['team'] for _, p in rows)/len(rows) for tid, rows in history.items()}
    teams = {tid: int(v > .5) for tid, v in votes.items()}
    lineups = Counter(tuple(sorted(p['id'] for p in f['players'])) for f in frames
                      if len(f['players']) == 10)
    for ids, count in lineups.most_common():
        dark = sum(teams[k] for k in ids)
        if count < 5 or dark not in (4, 6):
            continue
        majority = int(dark == 6)
        uncertain = [k for k in ids if teams[k] == majority and abs(votes[k]-.5) < .25]
        if len(uncertain) == 1:
            teams[uncertain[0]] = 1-majority
    return teams


def _reconnect(frames, history, teams):
    """Join separated track fragments only when both ends have a clear best match."""
    candidates = defaultdict(list)
    starts = defaultdict(list)
    for tid, rows in history.items():
        if len(rows) >= 4:
            starts[rows[0][0]].append(tid)
    for old, rows in history.items():
        i, last = rows[-1]
        if len(rows) < 4 or not last['xy']:
            continue
        for j in range(i+4, min(i+26, len(frames))):
            if frames[j]['shot'] != frames[i]['shot']:
                break
            for new in starts.get(j, ()):
                first = history[new][0][1]
                if teams[old] != teams[new] or not first['xy']:
                    continue
                distance = dist(last['xy'], first['xy'])
                if distance > 4 + 1.5*(j-i):
                    continue
                # Compare short forward and backward projections. Longer gaps
                # carry more uncertainty, so don't extrapolate the full path.
                prev, following = rows[-4], history[new][3]
                cost = distance
                if prev[1]['xy'] and following[1]['xy']:
                    delta = np.subtract(first['xy'],last['xy'])
                    v = np.subtract(last['xy'],prev[1]['xy'])/(i-prev[0])
                    w = np.subtract(following[1]['xy'],first['xy'])/(following[0]-j)
                    if max(np.linalg.norm(v),np.linalg.norm(w)) <= 4:
                        cost = np.linalg.norm(delta - min(5,(j-i)/2)*(v+w))
                if cost > 16:
                    continue
                cost += .5*(j-i)
                candidates[old].append((cost,new))
    incoming = defaultdict(list)
    for old, options in candidates.items():
        for cost, new in options:
            incoming[new].append((cost,old))

    def clear_best(options):
        ranked = sorted(options)
        if len(ranked) == 1 or ranked[1][0]-ranked[0][0] >= 5:
            return ranked[0][1]

    # Work backwards to include any later fragments in a chain.
    for old in sorted(candidates, key=lambda k: history[k][-1][0], reverse=True):
        new = clear_best(candidates[old])
        if new is not None and clear_best(incoming[new]) == old:
            rows = history.pop(new)
            for _, p in rows:
                p['id'] = old
            history[old].extend(rows)


def track(frames):
    observations = [p for f in frames for p in f['players']]
    if not observations:
        return
    centers = _team_centers(observations)
    for p in observations:
        p['team'] = _team(p['color'], centers)
    active, history = {}, defaultdict(list)
    counter = 0
    for index, f in enumerate(frames):
        if index and f['shot'] != frames[index-1]['shot']:
            active.clear()
        active = {tid: tr for tid, tr in active.items()
                  if index - tr.index <= (12 if len(history[tid]) >= 2 else 3)}
        for tr in active.values():
            tr.predict(f['motion'], index - tr.index)
        players = f['players']
        strong = [c for c, p in enumerate(players) if p['score'] >= .5]
        weak = [c for c, p in enumerate(players) if p['score'] < .5]
        matches = {}
        for candidates in (strong, weak):
            remaining = {k: v for k, v in active.items() if k not in matches.values()}
            group = [players[c] for c in candidates]
            pairs = _associate(remaining, group, index)
            # A fresh homography after a pan can move the entire lineup in
            # court coordinates while the image tracks remain continuous.
            if (candidates is strong and f.get('mapping') == 'auto' and
                    len(group) >= 3 and len(pairs) < len(group)/2):
                recent = {k:v for k,v in remaining.items() if v.index == index-1}
                retry = _associate(recent, group, index, check_court=False)
                if len(retry) >= max(3, .7*len(group)):
                    pairs = retry
            matches.update({candidates[c]: tid for c, tid in pairs.items()})
        # Only established identities may use low-confidence detections.
        order = sorted(range(len(players)), key=lambda c: (c not in matches, -players[c]['score']))
        kept = []
        for col in order:
            p = players[col]
            if len(kept) == 10:
                break
            pos, color = _center(p), p.pop('color')
            height = p['box'][3] - p['box'][1]
            velocity = np.zeros(2)
            if col in matches:
                tid = matches[col]
                old = active[tid]
                gap = index - old.index
                velocity = old.velocity + .48*(pos-old.position)/gap
                color = .9*old.color + .1*color
            else:
                if p['score'] < .5:
                    continue
                counter += 1
                tid = counter
            p['id'] = tid
            active[tid] = Track(index, pos, velocity, color, height, p['xy'], _team(color, centers))
            kept.append(p)
            history[tid].append((index, p))
        f['players'] = kept

    _resolve_crossings(frames, history)
    teams = _lineup_teams(frames, history)
    _reconnect(frames, history, teams)
    for tid, records in history.items():
        if len(records) < 3 and max(p['score'] for _, p in records) < .88:
            for index, p in records:
                frames[index]['players'].remove(p)
            continue
        team = teams[tid]
        for _, p in records:
            p['team'] = team
        for (i, p), (j, q) in zip(records, records[1:]):
            if j-i in (2, 3) and p['xy'] and q['xy'] and dist(p['xy'], q['xy']) < 10:
                for k in range(i+1, j):
                    f = frames[k]
                    if f['matrix'] and len(f['players']) < 10:
                        xy = np.array(p['xy']) + (np.array(q['xy'])-p['xy'])*(k-i)/(j-i)
                        f['players'].append(dict(team=team, id=tid, xy=xy.tolist(), estimated=True))
