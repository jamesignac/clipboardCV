"""Fit compact action models on four games and select event thresholds on two more."""
import json
from collections import defaultdict

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier

from backend.tactics import context, drives, screens, margin, peaks
from tools.evaluate import load_game, score
from tools.fetch import DATA, TRAIN, VALIDATION


def examples(games):
    for game in games:
        sequences, labels, count = load_game(game)
        if len(sequences) != count:
            raise ValueError(f'Missing usable chances in {game}')
        by_chance = defaultdict(list)
        for label in labels:
            by_chance[label['chance']].append(label)
        for key, frames in sequences.items():
            ctx = context(frames, offense=0)
            yield key, frames, by_chance[key], list(drives(frames,*ctx)) + list(screens(frames,*ctx))


def positive(candidate, frames, labels):
    return any(e['kind'] == candidate.kind and tuple(e['actors']) == candidate.actors
               and abs(e['start']-frames[candidate.start]['t']) <= .25 for e in labels)


def export_model(clf, names, prior):
    def encode(tree, i):
        if tree.children_left[i] < 0:
            return float(tree.value[i,0,0]*clf.learning_rate)
        return [names[tree.feature[i]], float(tree.threshold[i]),
                encode(tree,tree.children_left[i]), encode(tree,tree.children_right[i])]
    return dict(bias=float(np.log(prior/(1-prior))),
                trees=[encode(t.tree_,0) for t in clf.estimators_[:,0]])


def fit(rows):
    features, labels = zip(*rows)
    names = list(features[0])
    X = np.array([[f[k] for k in names] for f in features], dtype=np.float32)
    y = np.array(labels, dtype=int)
    # Bound the influence of the many easy negative proposals.
    weights = np.where(y, min(10., (len(y)-y.sum())/y.sum()), 1.)
    clf = GradientBoostingClassifier(n_estimators=55, max_depth=3, learning_rate=.095,
                                     min_samples_leaf=18, random_state=11)
    clf.fit(X, y, sample_weight=weights)
    model = export_model(clf, names, np.average(y, weights=weights))
    np.testing.assert_allclose([margin(model, row) for row in features],
                               clf.decision_function(X), atol=1e-6)
    return model


def calibrate(kind, model, validation):
    ranked = [(key, frames, [(margin(model,c.features),c) for c in candidates if c.kind==kind])
              for key,frames,_,candidates in validation]
    truth = [e for _,_,labels,_ in validation for e in labels if e['kind']==kind]
    def evaluate(threshold):
        pred = [dict(kind=kind, actors=list(c.actors), chance=key, start=frames[c.start]['t'])
                for key,frames,items in ranked for c in peaks(items,frames,threshold)]
        return score(pred, truth)[kind]
    # Select on whole events with the correct players, never on frame accuracy.
    grid = [(t/4, evaluate(t/4)) for t in range(-16, 13)]
    threshold, report = max(grid, key=lambda pair: (pair[1]['actor_f1'],pair[1]['precision']))
    model['threshold'] = threshold
    return report


def train():
    rows = defaultdict(list)
    for _,frames,labels,candidates in examples(TRAIN):
        for c in candidates:
            rows[c.kind].append((c.features,positive(c,frames,labels)))
    validation = list(examples(VALIDATION))
    models = {}
    for kind in ('drive','screen'):
        print(kind, len(rows[kind]), 'proposals', sum(y for _,y in rows[kind]), 'positive', flush=True)
        model = fit(rows[kind])
        report = calibrate(kind, model, validation)
        print(kind, 'validation', model['threshold'], report, flush=True)
        models[kind] = model
    return dict(source='SkillCorner Open Data Basketball', train=TRAIN, validation=VALIDATION, models=models)


if __name__ == '__main__':
    # Stage the artifact separately so a failed experiment cannot change serving.
    dest = DATA / 'tactics.json'
    dest.write_text(json.dumps(train(), separators=(',',':'))+'\n')
    print('Candidate saved to',dest)
