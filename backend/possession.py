"""Estimate changes of control from direct observations within each camera shot."""
from collections import Counter
from itertools import groupby


def assign(frames):
    for _, group in groupby(frames, key=lambda f: f['shot']):
        shot = list(group)
        observed = []
        for f in shot:
            team = next((p['team'] for p in f['players'] if p['id'] == f.get('handler')), None)
            observed.append(None if f.get('inferred') else team)

        # A brief overlap, pass in flight or hidden ball must not flip all ten
        # markers. Confirm the new team within 0.75 s, then backdate to first touch.
        starts = []
        for i, team in enumerate(observed):
            if team is None or (starts and team == starts[-1][1]):
                continue
            votes = [observed[j] for j in range(i,min(i+7,len(shot)))
                     if shot[j]['t']-shot[i]['t'] <= .76]
            direct = [v for v in votes if v is not None]
            if direct[:5].count(team) >= 4:
                starts.append((i,team))
                # Review the whole shot. A short A-B-A reversal often comes from
                # the nearest defender being mistaken for the dribbler.
                if len(starts) >= 3:
                    k = starts[-2][0]
                    if (shot[i]['t']-shot[k]['t'] <= .75 and
                            not any(f.get('corrected') for f in shot[k:i])):
                        del starts[-2:]

        if starts:
            starts[0] = (0,starts[0][1])
        else:
            counts = Counter(t for t in observed if t is not None)
            starts = [(0, counts.most_common(1)[0][0] if counts else None)]
        for k,(start,team) in enumerate(starts):
            stop = starts[k+1][0] if k+1 < len(starts) else len(shot)
            for f in shot[start:stop]:
                if team is None and not f['players']:
                    f.pop('offense', None)
                else:
                    f['offense'] = team
