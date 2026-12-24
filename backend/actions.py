"""Conservative tactical candidates from short track histories, with times in seconds."""
from collections import Counter
from itertools import groupby
from math import dist
import json
from pathlib import Path
from .tactics import context, drives, screens, margin, models, peaks
from .possession import assign
from .shots import attempts
from .defense import recoveries


def infer(frames, offense=None, basket=None):
    """Annotate automatic attacking teams and return events in playback order."""
    params = Path(__file__).resolve().parents[1] / "models/exchange.json"
    # Fitted on known exchanges and checked on full validation sequences.
    threshold = json.loads(params.read_text())['handoff_feet'] if params.exists() else 7.
    # A shot can span a possession change. Only a camera cut ends the evidence.
    output=attempts(frames)
    # Keep direct team changes available even when the coach locks the display.
    assign(frames)
    output.extend(recoveries(frames,output,offense,basket))
    breaks = [e['contact'] if e['kind']=='shot' else e['start'] for e in output]
    def segment(f):
        return f['shot'], offense if offense is not None else f.get('offense')

    for (_, active),seq in groupby(frames,key=segment):
        fs=list(seq)
        ctx = context(fs, active, basket)
        pos, team, hands, attacking, rim = ctx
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
                if (a!=h and team[a]==team[h]==attacking and times[i]-times[j]<=1.15
                        and not any(times[j]<t<=times[i] for t in breaks)):
                    mid=(i+j)//2
                    valid=[k for k in range(j,i+1) if a in pos[k] and h in pos[k]]
                    if valid:
                        k=min(valid,key=lambda t:abs(t-mid))
                        gap=dist(pos[k][a],pos[k][h])
                        if gap<55:
                            kind='handoff' if gap<=threshold else 'pass'
                            emit(kind,j,i,[a,h],f'Control changed with players {gap:.1f} ft apart')
            previous=h,observed[-1]
        if attacking is None:
            continue
        for kind, proposals in [('drive', drives), ('screen', screens)]:
            model = models()[kind]
            ranked = [(margin(model, c.features), c) for c in proposals(fs, *ctx)]
            for c in peaks(ranked, fs, model['threshold']):
                if kind == 'drive':
                    evidence = f"Handler advanced {c.features['gain']:.1f} ft toward the rim"
                else:
                    label = 'On-ball' if c.features['on_ball'] >= 4 else 'Off-ball'
                    evidence = f"{label} crossing with a defender {c.features['nearest']:.1f} ft away"
                output.append(dict(kind=kind, start=times[c.start], end=times[c.end],
                                   actors=list(c.actors), evidence=evidence, source='suggested'))
        for i,here in enumerate(pos):
            if i<6:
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
                if start-end>=6 and start>=11 and actor not in hands[j:i+1] and actor!=handler and end<=12:
                    emit('cut',j,i,[actor],f'Off-ball run gained {start-end:.1f} ft toward the rim')
    return sorted(output,key=lambda e:e['start'])
