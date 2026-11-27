import json
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, accuracy_score, confusion_matrix, classification_report
from sklearn.utils.class_weight import compute_sample_weight

RATIO_CODES=['ROA','ROE','ROS','L1','L2','L3','ATD','DTR','TAT','ITD','DA','DE','FL','ROI','DIR','DCR','ACR','LP','BL','LRR','WAR']
FEATURES=[f'{r}_tminus{yr}' for yr in (3,2,1) for r in RATIO_CODES]
TARGET='target'; DATA='data/slovak_sme_combined.csv'

def prep(scale=False):
    steps=[('imputer',SimpleImputer(strategy='median'))]
    if scale: steps.append(('scale',RobustScaler()))
    return ColumnTransformer([('num',Pipeline(steps),FEATURES)],remainder='drop')

def main():
    p=Path(DATA)
    if not p.exists(): raise FileNotFoundError(f'{DATA} not found. Run: python download_data.py')
    df=pd.read_csv(p); X=df[FEATURES]; y=df[TARGET].astype(int)
    if y.nunique()!=2: raise ValueError('Both classes are required.')
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,random_state=42,stratify=y)
    models={
      'Logistic Regression':Pipeline([('prep',prep(True)),('model',LogisticRegression(max_iter=3000,class_weight='balanced',random_state=42))]),
      'Random Forest':Pipeline([('prep',prep()),('model',RandomForestClassifier(n_estimators=250,max_depth=10,min_samples_leaf=2,class_weight='balanced_subsample',n_jobs=-1,random_state=42))]),
      'Gradient Boosting':Pipeline([('prep',prep()),('model',HistGradientBoostingClassifier(max_iter=180,learning_rate=.07,max_leaf_nodes=31,random_state=42))])}
    rows=[]; fitted={}
    weights=compute_sample_weight('balanced',ytr)
    for name,m in models.items():
        print('Training',name,'...')
        if name=='Gradient Boosting': m.fit(Xtr,ytr,model__sample_weight=weights)
        else: m.fit(Xtr,ytr)
        prob=m.predict_proba(Xte)[:,1]; pred=(prob>=.5).astype(int)
        rows.append(dict(model=name,accuracy=accuracy_score(yte,pred),precision=precision_score(yte,pred,zero_division=0),recall=recall_score(yte,pred,zero_division=0),f1=f1_score(yte,pred,zero_division=0),roc_auc=roc_auc_score(yte,prob)))
        fitted[name]=m
    metrics=pd.DataFrame(rows).sort_values(['roc_auc','f1'],ascending=False)
    best_name=metrics.iloc[0].model; best=fitted[best_name]
    prob=best.predict_proba(Xte)[:,1]; pred=(prob>=.5).astype(int)
    Path('models').mkdir(exist_ok=True); Path('outputs').mkdir(exist_ok=True)
    joblib.dump(best,'models/best_model.joblib')
    meta={'best_model':best_name,'features':FEATURES,'ratio_codes':RATIO_CODES,'threshold':.5,'total_rows':len(df),'train_rows':len(Xtr),'test_rows':len(Xte),'bankrupt_rows':int(y.sum()),'nonbankrupt_rows':int((1-y).sum()),'bankruptcy_rate':float(y.mean()),'dataset':'Drotar et al. (2019), Dataset of financial ratios of Slovak companies, Mendeley Data V2, DOI 10.17632/j89csb932y.2','feature_medians':{k:float(v) if pd.notna(v) else 0.0 for k,v in Xtr.median(numeric_only=True).items()}}
    Path('models/metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    metrics.to_csv('outputs/model_comparison.csv',index=False)
    pd.DataFrame(confusion_matrix(yte,pred),index=['Actual non-bankrupt','Actual bankrupt'],columns=['Pred non-bankrupt','Pred bankrupt']).to_csv('outputs/confusion_matrix.csv')
    Path('outputs/classification_report.txt').write_text(classification_report(yte,pred,digits=4,zero_division=0),encoding='utf-8')
    print('\n',metrics.to_string(index=False)); print('\nSelected:',best_name)
if __name__=='__main__': main()
