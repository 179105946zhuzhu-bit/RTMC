import argparse,json
from pathlib import Path
import pandas as pd

def main():
    p=argparse.ArgumentParser(); p.add_argument('root',type=Path); p.add_argument('--output',default='convergence.csv'); a=p.parse_args()
    rows=[]
    for f in a.root.rglob('train_log.json'):
        rows.extend(dict(run=str(f.parent.relative_to(a.root)),**r) for r in json.loads(f.read_text()))
    if not rows: raise ValueError('No training logs')
    pd.DataFrame(rows).to_csv(a.output,index=False)

if __name__=='__main__': main()
