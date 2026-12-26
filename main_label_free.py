import argparse
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

def main():
    p=argparse.ArgumentParser(); p.add_argument('root',type=Path); p.add_argument('--output',default='stability.csv'); a=p.parse_args()
    rows=[]
    for folder in sorted(a.root.glob('*/*/*/proposed')):
        files=sorted(folder.glob('seed_*/outputs.npz'))
        if len(files)<2: continue
        labels=[np.load(f)['pseudo'] for f in files]
        rows.append(dict(window=folder.parts[-4],keep_ratio=folder.parts[-3],dataset=folder.parts[-2],stability=np.mean([adjusted_rand_score(x,y) for x,y in combinations(labels,2)])))
    if not rows: raise ValueError('Expected root/window/ratio/dataset/proposed/seed_*/outputs.npz')
    df=pd.DataFrame(rows); df['selected']=False
    for _,g in df.groupby('dataset'): df.loc[g.stability.idxmax(),'selected']=True
    df.to_csv(a.output,index=False)

if __name__=='__main__': main()
