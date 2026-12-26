import argparse
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

def main():
    p=argparse.ArgumentParser(); p.add_argument('npz'); p.add_argument('--output',default='embedding.png'); a=p.parse_args()
    with np.load(a.npz) as f:
        x=f['z'] if 'z' in f else f['h']; x=x.reshape(len(x),-1); y=f['y']
    if len(x)<3: raise ValueError('Need at least three samples')
    z=TSNE(n_components=2,perplexity=min(30,len(x)-1),random_state=42).fit_transform(x)
    for c in np.unique(y): plt.scatter(*z[y==c].T,s=12,label=str(c))
    plt.legend(); plt.tight_layout(); plt.savefig(a.output,dpi=300); plt.close()

if __name__=='__main__': main()
