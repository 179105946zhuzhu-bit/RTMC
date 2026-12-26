import argparse
from .runner import main as run

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--parameter', choices=['window','keep_ratio','rank','tau_sel'], required=True)
    p.add_argument('--values', nargs='+', required=True)
    a, rest=p.parse_known_args()
    for v in a.values:
        run(['--variants','proposed','--'+a.parameter,v,'--results_dir',f'results/sensitivity/{a.parameter}/{v}',*rest])

if __name__=='__main__': main()
