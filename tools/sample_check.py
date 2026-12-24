"""Sparse development labels for the fetched 1280x720 sample, independent of track numbering."""
from pathlib import Path
import sys
import json
import numpy as np
from scipy.optimize import linear_sum_assignment

# Foot locations in pixels, by visible jersey. None means ambiguous or off-screen.
# White 0, 8, 27, 29, 42. Red 1, 32, 33, 55, 81.
POINTS = {
    0: [(830,390),(610,380),(999,470),(663,500),(646,380),(265,403),(435,390),(570,378),(624,451),(421,485)],
    34: [(655,335),(1015,390),(647,490),(20,590),(510,370),(575,365),(575,460),(856,393),(451,388),(167,488)],
    48: [(410,319),(918,402),(680,495),(88,589),(787,381),(470,355),(591,469),(865,407),(637,387),(253,508)],
    58: [(515,304),(777,354),(930,509),(101,620),(864,401),(462,362),(705,451),(854,370),(602,401),(277,508)],
    65: [(533,350),(775,348),(1052,507),(110,652),(740,435),(505,365),(759,467),(678,391),(538,417),(303,528)],
    88: [(497,331),(857,355),(683,620),(790,655),(900,472),(460,413),(765,612),(661,408),(646,479),(610,614)],
    96: [(521,320),(869,358),(569,564),(975,556),(1003,456),(442,417),(854,538),(639,395),(671,480),(510,568)],
    121: [(427,320),(867,369),(332,588),(905,641),(677,414),(444,381),(743,540),(760,398),(503,452),(296,561)],
    136: [(317,450),(874,405),(215,568),None,(555,423),(388,448),(630,560),(805,427),(530,449),(255,549)],
    156: [(245,465),(948,368),(236,588),None,(657,416),(257,407),(542,558),(511,421),(370,470),(421,616)],
    160: [(161,406),(884,360),(295,577),None,(608,403),(232,348),(598,545),(358,368),(161,435),(499,630)],
}
# Only obvious hand control or airborne passes on visual inspection.
CONTROL = {0:2, 34:1, 48:1, 64:1, 72:2, 78:None, 88:3, 96:3, 116:None, 121:1, 144:None, 148:8, 152:8, 160:7}

# Visible intersections of the lane, baseline and sidelines. Approximate
# manual pixel clicks paired with their court coordinates in feet.
LANDMARKS = {
    0: [(74,366,19,17), (1246,373,75,17)],
    40: [(367,279,0,0), (236,350,0,17), (600,376,19,17), (1199,329,47,0)],
    84: [(325,390,0,17), (125,497,0,33)],
    104: [(292,399,0,17), (76,513,0,33), (614,563,19,33)],
    136: [(444,340,0,0), (44,557,0,33), (765,478,19,17), (616,612,19,33)],
    160: [(279,389,19,17), (123,536,19,33), (1098,303,47,0)],
}


def court_errors(frames):
    errors = []
    for i, points in LANDMARKS.items():
        matrix = frames[i]['matrix']
        if matrix is None:
            continue
        for u,v,x,y in points:
            projected = np.asarray(matrix) @ [u/1280, v/720, 1]
            if abs(projected[2]) > 1e-8:
                errors.append(np.linalg.norm(projected[:2]/projected[2] - [x,y]))
    return errors


def measure(frames):
    if len(frames) != 162 or any(abs(f['t']-i/8) > .001 for i,f in enumerate(frames)):
        raise ValueError("Expected the 162 frames of the public sample at 8 Hz")
    matches = {}
    for i, points in POINTS.items():
        visible = [j for j,p in enumerate(points) if p]
        players = [p for p in frames[i]['players'] if p.get('box')]
        feet = [[(a+c)*640, d*720] for a,b,c,d in (p['box'] for p in players)]
        costs = np.array([[np.linalg.norm(np.subtract(points[j], foot)) for foot in feet] for j in visible])
        for r,c in zip(*linear_sum_assignment(costs)):
            if costs[r,c] <= 45:
                matches[i,visible[r]] = players[c]
    ids = {k:matches[0,k]['id'] for k in range(10) if (0,k) in matches}
    correct = sum(p['id']==ids.get(k) for (i,k),p in matches.items() if i)
    team = sum(p['team']==int(k>=5) for (i,k),p in matches.items())
    print("matched, total",len(matches),sum(bool(p) for row in POINTS.values() for p in row))
    print("stable from first frame",correct,"of",sum(bool(p) for i,row in POINTS.items() if i for p in row))
    print("correct team",team,"of",len(matches))
    print("identity disagreements",[(i,k,p['id']) for (i,k),p in matches.items() if i and p['id']!=ids.get(k)])
    misses = [(i,frames[i]['handler'],ids.get(k)) for i,k in CONTROL.items()
              if (k is not None and k not in ids) or frames[i]['handler']!=ids.get(k)]
    print("control",len(CONTROL)-len(misses),"of",len(CONTROL),"disagreements",misses)
    print("unique IDs",len({p['id'] for f in frames for p in f['players']}))
    errors = court_errors(frames)
    print("mapped frames",sum(f['matrix'] is not None for f in frames),"of",len(frames))
    print("mapped landmarks",len(errors),"of",sum(map(len,LANDMARKS.values())))
    if errors:
        print(f"landmark error (ft) median {np.median(errors):.2f} max {max(errors):.2f}")


if __name__ == '__main__':
    for filename in sys.argv[1:]:
        print(filename)
        measure(json.loads(Path(filename).read_text())['frames'])
