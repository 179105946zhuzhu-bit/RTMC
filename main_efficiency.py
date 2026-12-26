import argparse
import pandas as pd

def main():
    p=argparse.ArgumentParser(); p.add_argument('csv'); p.add_argument('--output',default='efficiency.csv'); a=p.parse_args()
    df=pd.read_csv(a.csv); df.groupby(['dataset','method']).seconds.agg(['mean','std','count']).to_csv(a.output)

if __name__=='__main__': main()
