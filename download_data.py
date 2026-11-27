"""Prepare the official Drotar et al. (2019) Slovak SME dataset already downloaded by the user.
Place the 32 original CSV files in ./data (or ./data/raw_slovak_sme). No internet is required.
"""
from pathlib import Path
import re
import pandas as pd

DATA=Path('data')
OUT=DATA/'slovak_sme_combined.csv'
RATIO_CODES=['ROA','ROE','ROS','L1','L2','L3','ATD','DTR','TAT','ITD','DA','DE','FL','ROI','DIR','DCR','ACR','LP','BL','LRR','WAR']
FEATURES=[f'{r}_tminus{yr}' for yr in (3,2,1) for r in RATIO_CODES]

def read_original(path):
    # Original files use semicolon separators and decimal commas.
    df=pd.read_csv(path, sep=';', decimal=',', na_values=['NA','NaN',''], engine='python')
    # First column is only a row identifier.
    if len(df.columns)==64:
        df=df.iloc[:,1:]
    if df.shape[1] != 63:
        raise ValueError(f'{path.name}: expected 63 financial-ratio columns, found {df.shape[1]}')
    df.columns=FEATURES
    return df.apply(pd.to_numeric, errors='coerce')

def main():
    candidates=[]
    for base in [DATA, DATA/'raw_slovak_sme']:
        if base.exists(): candidates += list(base.glob('*.csv'))
    candidates=[p for p in candidates if re.match(r'^(non)?bankrupt_(agriculture|construction|manufacture|retail)_\d+_year_',p.name)]
    candidates=sorted(set(candidates))
    if not candidates:
        raise FileNotFoundError('No original dataset CSVs found. Extract j89csb932y-2.zip into the project data folder, then run this script again.')
    frames=[]
    for p in candidates:
        d=read_original(p)
        d['target']=0 if p.name.startswith('nonbankrupt_') else 1
        m=re.match(r'^(?:non)?bankrupt_([^_]+)_(\d+)_year_',p.name)
        d['industry']=m.group(1); d['evaluation_year']=int(m.group(2)); d['source_file']=p.name
        frames.append(d)
    out=pd.concat(frames,ignore_index=True)
    if out['target'].nunique()!=2: raise RuntimeError('Prepared data does not contain both bankruptcy classes.')
    OUT.parent.mkdir(exist_ok=True)
    out.to_csv(OUT,index=False)
    print(f'Prepared {len(out):,} rows from {len(candidates)} official CSV files.')
    print(out['target'].value_counts().rename(index={0:'Non-bankrupt',1:'Bankrupt'}).to_string())
    print('\nIndustries:', ', '.join(sorted(out.industry.unique())))
    print('Evaluation years:', ', '.join(map(str,sorted(out.evaluation_year.unique()))))
    print('Saved:', OUT)

if __name__=='__main__': main()
