import argparse
import pandas as pd
from scipy.stats import wilcoxon

def main():
    p=argparse.ArgumentParser(); p.add_argument('csv'); p.add_argument('--reference',default='proposed'); p.add_argument('--output',default='significance.csv'); a=p.parse_args()
    df=pd.read_csv(a.csv); rows=[]
    for metric in ['ACC','ARI']:
        t=df.pivot(index='dataset',columns='method',values=metric+'_mean')
        group=[]
        for method in t.columns:
            if method==a.reference: continue
            pair=t[[a.reference,method]].dropna()
            if len(pair)!=len(t): raise ValueError('Incomplete paired dataset coverage')
            diff=pair.iloc[:,0]-pair.iloc[:,1]
            pv=1.0 if (diff==0).all() else wilcoxon(diff,alternative='two-sided').pvalue
            group.append(dict(metric=metric,method=method,n=len(pair),p=float(pv)))
        last=0
        for i,row in enumerate(sorted(group,key=lambda x:x['p'])):
            last=max(last,min(1,(len(group)-i)*row['p'])); row['holm_p']=last; rows.append(row)
    pd.DataFrame(rows).to_csv(a.output,index=False)

if __name__=='__main__': main()
