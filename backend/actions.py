"""Conservative tactical candidates from short track histories, with times in seconds."""
from collections import Counter
from itertools import groupby
from math import dist
import json
from pathlib import Path


def infer(frames, offense=None, basket=None):
    params = Path(__file__).resolve().parents[1] / "models/exchange.json"
    threshold = json.loads(params.read_text())['handoff_feet'] if params.exists() else 5.
    output=[]
    for _,seq in groupby(frames,key=lambda f:f['shot']):
        fs=list(seq)
        pos=[{p['id']:p['xy'] for p in f['players'] if p['xy'] and not p.get('estimated')} for f in fs]
        team={p['id']:p['team'] for f in fs for p in f['players']}
        hands=[f.get('handler') for f in fs]
        votes=Counter(team[h] for h in hands if h in team)
        attacking=offense if offense is not None else votes.most_common(1)[0][0] if votes else None
        xs=[xy[0] for frame in pos for xy in frame.values()]
        side=basket or ('left' if sum(xs)<47*len(xs) else 'right')
        rim=(5.25 if side=='left' else 88.75,25)
        times=[f['t'] for f in fs]
        last={}
        def emit(kind, i, j, actors, evidence):
            key=(kind,*actors)
            if times[i]-last.get(key,-10)<1.15:
                return
            last[key]=times[j]
            output.append(dict(kind=kind,start=times[i],end=times[j],actors=list(actors),
                               evidence=evidence,source='suggested'))
        # Require at least two observations at each end of a transfer.
        previous=None
        for h, indexes in groupby(range(len(fs)),key=lambda i:hands[i]):
            idx=list(indexes)
            observed = [k for k in idx if not fs[k].get('inferred')]
            if h is None or len(observed)<2 or h not in team:
                continue
            i=observed[0]
            if previous:
                a,j=previous
                if a!=h and team[a]==team[h]==attacking and times[i]-times[j]<=1.15:
                    mid=(i+j)//2
                    valid=[k for k in range(j,i+1) if a in pos[k] and h in pos[k]]
                    if valid:
                        k=min(valid,key=lambda t:abs(t-mid))
                        gap=dist(pos[k][a],pos[k][h])
                        if gap<55:
                            kind='handoff' if gap<=threshold else 'pass'
                            emit(kind,j,i,[a,h],f'Control changed with players {gap:.1f} ft apart')
            previous=h,observed[-1]
        for i,here in enumerate(pos):
            if i<6 or attacking is None:
                continue
            j=i-6
            if times[i]-times[j]>1.0:
                continue
            known=Counter(h for h in hands[j:i+1] if h is not None and team.get(h)==attacking)
            if not known:
                continue
            handler,n=known.most_common(1)[0]
            if n<4:
                continue
            for actor in here.keys() & pos[j].keys():
                if team[actor]!=attacking:
                    continue
                end=dist(here[actor],rim)
                start=dist(pos[j][actor],rim)
                if start-end>=6 and end<=17 and start>=11:
                    if actor==handler and n>=5 and hands[i]==actor:
                        emit('drive',j,i,[actor],f'Handler advanced {start-end:.1f} ft toward the rim')
                    elif actor not in hands[j:i+1] and actor!=handler and end<=12:
                        emit('cut',j,i,[actor],f'Off-ball run gained {start-end:.1f} ft toward the rim')
                # A screener stays near a defender while a teammate moves past.
                if actor==handler or dist(pos[j][actor],here[actor])>3:
                    continue
                mid=pos[i-3]
                if actor not in mid:
                    continue
                for runner in mid.keys() & here.keys() & pos[j].keys():
                    if team[runner]!=attacking or runner==actor:
                        continue
                    if dist(mid[actor],mid[runner])>6 or dist(pos[j][runner],here[runner])<4:
                        continue
                    if not any(team[d]!=attacking and dist(mid[d],mid[actor])<4.5
                               and dist(mid[d],mid[runner])<6 for d in mid):
                        continue
                    label='On-ball' if runner==handler else 'Off-ball'
                    emit('screen',j,i,[actor,runner],f'{label} crossing near a stationary teammate and defender')
    return sorted(output,key=lambda e:e['start'])
