"""Evalúa KF, PF200, PF1000 y el baseline 'aire RTD' en los 4 escenarios. uso: python scripts/run_experiments.py [dev|test]"""
import sys, json, csv
sys.path.insert(0, 'src')
import numpy as np
from sam_e3.experiment import run_one, score
from sam_e3.io import SCEN
split = sys.argv[1] if len(sys.argv) > 1 else 'test'
seeds = range(101, 106) if split == 'dev' else range(201, 206)
cfg = json.load(open('configs/config.json'))
per = []; keep = {}
for sc in SCEN:
    for s in seeds:
        meas, tr, res = run_one('data', sc, s, cfg)
        rows = score(meas, tr, res, cfg)
        for (name, lab), v in rows.items():
            if lab in ('estable', 'todo'): per.append(dict(split=split, scen=sc, seed=s, method=name, window=lab, **v))
            elif lab in ('alarma', 'alarma_estres'): per.append(dict(split=split, scen=sc, seed=s, method=name, window=lab, **v))
            elif lab == 'cost': per.append(dict(split=split, scen=sc, seed=s, method=name, window='cost', cost=v))
            elif lab == 'nfail': per.append(dict(split=split, scen=sc, seed=s, method=name, window='nfail', nfail=v))
        if s == seeds[0]:
            keep[sc] = (meas, tr, res)
keys = sorted({k for r in per for k in r}); 
with open(f'results/per_run_{split}.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(per)
import pickle; pickle.dump(keep, open(f'results/keep_{split}.pkl', 'wb'))
print('listo', len(per))
