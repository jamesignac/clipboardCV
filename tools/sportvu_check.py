"""Mask two teammates in historical NBA trajectories. No video or appearance labels."""
import argparse
import json
import subprocess
from collections import Counter

import numpy as np

from backend.tracking import track
from tools.fetch import DATA, download

BASE = "https://raw.githubusercontent.com/linouk23/NBA-Player-Movements/f7d4cf2c7e607029abfd5715a0d4073bedae328e/data/2016.NBA.Raw.SportVU.Game.Logs/"
GAMES = {
    'cha-tor': ('CHA.at.TOR', '0021500492', '48ab77ffdec6bd969cda460056faafed396aaa74f790c95a8dd0b5dc5c13ccf4'),
    'dal-mia': ('DAL.at.MIA', '0021500491', '6945677b894d70551fff9beaa72af32e4f5d4ca143449f520906df035974c4b4'),
}


def windows(game):
    # Broadcast events contain repeated moments. Deduplicate by camera timestamp.
    moments = {m[1]:m for e in game['events'] for m in e['moments']}
    segment = []
    last = None
    for stamp, m in sorted(moments.items()):
        lineup = {(team,pid):(x,y) for team,pid,x,y,_ in m[5] if pid > 0}
        if (last is None or not 30 <= stamp-last <= 50 or
                (segment and segment[-1].keys() != lineup.keys())):
            segment = []
        last = stamp
        if sorted(Counter(team for team,_ in lineup).values()) != [5,5]:
            segment = []
            continue
        segment.append(lineup)
        if len(segment) == 125:
            yield [segment[round(i*25/8)] for i in range(40)]
            segment = []


def measure_gap(segment, hidden, length):
    # Idealized overhead boxes and two uniform colors isolate association errors.
    frames = []
    for i, lineup in enumerate(segment):
        players = []
        light = min(team for team,_ in lineup)
        for key,(x,y) in sorted(lineup.items()):
            if key in hidden and 8 <= i < 8+length:
                continue
            u, v = x/94, y/50
            players.append(dict(key=key, xy=[x,y], score=.95,
                                color=np.full(3, 200. if key[0]==light else 40.),
                                box=[u-.02,v-.12,u+.02,v]))
        frames.append(dict(t=i/8, players=players, motion=None, matrix=None, shot=0))
    track(frames)
    def identities(i):
        return {p['key']:p['id'] for p in frames[i]['players'] if 'key' in p}
    before, after = identities(7), identities(8+length)
    return Counter('correct' if before[k]==after.get(k) else
                   'wrong_id' if after.get(k) in before.values() else 'lost' for k in hidden)


def load_game(key):
    name, game_id, digest = GAMES[key]
    path = DATA/f'sportvu-{key}.7z'
    download(path, BASE+f'01.01.2016.{name}.7z', digest)
    return json.loads(subprocess.check_output(['tar','-xOf',str(path),game_id+'.json']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', choices=GAMES, default='cha-tor')
    args = parser.parse_args()
    game = load_game(args.game)
    groups = {n:Counter() for n in (4,8,16,24)}
    rng = np.random.default_rng(4070)
    for i,segment in enumerate(windows(game)):
        keys = sorted(segment[0])
        length = (4,8,16,24)[i%4]
        side = (i//4)%2
        hidden = {keys[j+5*side] for j in rng.choice(5,2,replace=False)}
        groups[length].update(measure_gap(segment,hidden,length))
    for length, counts in groups.items():
        print(length/8, 's', dict(counts), 'total', counts.total())


if __name__ == '__main__':
    main()
