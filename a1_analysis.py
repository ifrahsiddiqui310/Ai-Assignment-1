from pathlib import Path
import html
import json
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_score, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve

SEED = 42
OUT = Path(__file__).resolve().parent
FIG = OUT / 'figures'
FIG.mkdir(exist_ok=True)

def svg_start(title, width=820, height=440):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">', '<rect width="100%" height="100%" fill="white"/>', f'<text x="{width/2}" y="28" text-anchor="middle" font-family="Arial" font-size="18">{html.escape(title)}</text>']

def save_bar(counts, path):
    s=svg_start('Wisconsin Diagnostic Breast Cancer: class balance')
    colors=['#3572A5','#D55E00']; maxv=max(counts.values())
    for i,(k,v) in enumerate(counts.items()):
        x=230+i*220; h=300*v/maxv; y=370-h
        s += [f'<rect x="{x}" y="{y:.1f}" width="120" height="{h:.1f}" fill="{colors[i]}"/>', f'<text x="{x+60}" y="{y-8:.1f}" text-anchor="middle" font-family="Arial" font-size="14">{v}</text>', f'<text x="{x+60}" y="394" text-anchor="middle" font-family="Arial" font-size="14">{html.escape(k)}</text>']
    s += ['<text x="410" y="430" text-anchor="middle" font-family="Arial" font-size="13">Diagnosis (malignant is the positive class)</text>','</svg>']
    path.write_text('\n'.join(s), encoding='utf-8')

def save_feature_distributions(X, y, path):
    names=['mean radius','mean texture','mean perimeter','mean area']
    s=svg_start('Selected feature distributions by diagnosis',900,620)
    colors={0:'#3572A5',1:'#D55E00'}
    for k,name in enumerate(names):
        row,col=divmod(k,2); x0=100+col*420; y0=110+row*235
        vals=X[name].to_numpy(); bins=np.linspace(vals.min(),vals.max(),13)
        max_count=1
        hist={c:np.histogram(X.loc[y==c,name],bins=bins)[0] for c in (0,1)}
        max_count=max(int(v.max()) for v in hist.values())
        s.append(f'<text x="{x0+150}" y="{y0-16}" text-anchor="middle" font-family="Arial" font-size="14">{html.escape(name)}</text>')
        for c in (0,1):
            for b,v in enumerate(hist[c]):
                bw=270/len(bins[:-1]); h=145*int(v)/max_count
                s.append(f'<rect x="{x0+b*bw:.1f}" y="{y0+150-h:.1f}" width="{bw:.1f}" height="{h:.1f}" fill="{colors[c]}" fill-opacity="0.55"/>')
        s += [f'<line x1="{x0}" y1="{y0+150}" x2="{x0+275}" y2="{y0+150}" stroke="black"/>',f'<text x="{x0+138}" y="{y0+174}" text-anchor="middle" font-family="Arial" font-size="11">Value (overlaid counts; blue=benign, orange=malignant)</text>']
    s.append('</svg>')
    path.write_text('\n'.join(s),encoding='utf-8')

def save_heatmap(corr, path):
    n=len(corr); cell=20; left=260; top=55; s=svg_start('Training-set feature correlation (30 features)', 900, 850)
    vals=corr.to_numpy()
    for i,name in enumerate(corr.columns):
        s += [f'<text x="{left-8}" y="{top+i*cell+14}" text-anchor="end" font-family="Arial" font-size="8">{html.escape(name)}</text>']
        for j in range(n):
            v=float(vals[i,j]); red=int(255*max(0,v)); blue=int(255*max(0,-v)); green=int(245*(1-abs(v)))
            s.append(f'<rect x="{left+j*cell}" y="{top+i*cell}" width="{cell}" height="{cell}" fill="rgb({red},{green},{blue})"/>')
    s += [f'<text x="{left+n*cell/2}" y="{top+n*cell+28}" text-anchor="middle" font-family="Arial" font-size="12">Features (row and column)</text>','</svg>']
    path.write_text('\n'.join(s),encoding='utf-8')

def save_roc(y, scores, path):
    fpr,tpr,_=roc_curve(y,scores); x0,y0,x1,y1=90,370,760,70
    pts=' '.join(f'{x0+x*(x1-x0):.1f},{y0-y*(y0-y1):.1f}' for x,y in zip(fpr,tpr))
    s=svg_start('ROC curve — selected model on held-out test set')
    s += [f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y1}" stroke="#888" stroke-dasharray="5,5"/>',f'<polyline points="{pts}" fill="none" stroke="#0072B2" stroke-width="3"/>',f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y0}" stroke="black"/><line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}" stroke="black"/>','<text x="425" y="420" text-anchor="middle" font-family="Arial">False positive rate</text>','<text x="24" y="220" transform="rotate(-90 24 220)" text-anchor="middle" font-family="Arial">True positive rate</text>','</svg>']
    path.write_text('\n'.join(s),encoding='utf-8')

def save_cm(cm, path, title):
    s=svg_start(title, 500, 420); x0,y0=150,90; cell=100
    for i in range(2):
        for j in range(2):
            val=cm[i,j]; shade=255-int(150*val/max(1,cm.max()))
            s += [f'<rect x="{x0+j*cell}" y="{y0+i*cell}" width="{cell}" height="{cell}" fill="rgb({shade},{shade},255)" stroke="white"/>',f'<text x="{x0+j*cell+50}" y="{y0+i*cell+57}" text-anchor="middle" font-family="Arial" font-size="20">{val}</text>']
    s += ['<text x="250" y="330" text-anchor="middle" font-family="Arial">Predicted: benign (0) / malignant (1)</text>','<text x="75" y="190" transform="rotate(-90 75 190)" text-anchor="middle" font-family="Arial">Actual: benign (0) / malignant (1)</text>','</svg>']
    path.write_text('\n'.join(s),encoding='utf-8')

def metrics(y, pred, score):
    return {'accuracy':accuracy_score(y,pred),'precision_malignant':precision_score(y,pred,zero_division=0),'recall_malignant':recall_score(y,pred,zero_division=0),'f1_malignant':f1_score(y,pred,zero_division=0),'roc_auc':roc_auc_score(y,score)}

raw=load_breast_cancer(as_frame=True)
X=raw.data.copy()
y=(raw.target==0).astype(int).rename('malignant')
print('Dataset shape:', X.shape, '| target mapping: malignant=1 (positive), benign=0')
print('Class counts:', {('malignant' if k else 'benign'):int(v) for k,v in y.value_counts().sort_index().items()})
print('Null cells:', int(X.isna().sum().sum()), '| duplicate rows:', int(X.duplicated().sum()))
print('Summary statistics (all 30 features):\n', X.describe().round(2).to_string())
save_bar({'benign':int((y==0).sum()),'malignant':int((y==1).sum())},FIG/'class_balance.svg')
save_feature_distributions(X,y,FIG/'feature_distributions.svg')

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.20,stratify=y,random_state=SEED)
print(f'Train/test sizes: {len(X_train)}/{len(X_test)} (stratified 80/20, seed={SEED})')
cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
save_heatmap(X_train.corr(),FIG/'correlation_heatmap.svg')
log_grid=GridSearchCV(Pipeline([('scale',StandardScaler()),('model',LogisticRegression(max_iter=3000,random_state=SEED))]),{'model__C':[0.01,0.1,1,10,100]},scoring='f1',cv=cv,n_jobs=1,refit=True)
svm_grid=GridSearchCV(Pipeline([('scale',StandardScaler()),('model',SVC(kernel='rbf',random_state=SEED))]),{'model__C':[0.1,1,10,100],'model__gamma':['scale',0.01,0.1]},scoring='f1',cv=cv,n_jobs=1,refit=True)
rf=RandomForestClassifier(n_estimators=300,class_weight='balanced',random_state=SEED,n_jobs=1)
models={'Logistic Regression':log_grid,'RBF SVM':svm_grid,'Random Forest':rf}
results=[]; fitted={}
for name,est in models.items():
    if isinstance(est,GridSearchCV): est.fit(X_train,y_train); best=est.best_estimator_; cvmean=est.best_score_; cvstd=est.cv_results_['std_test_score'][est.best_index_]; params=est.best_params_
    else:
        scores=cross_val_score(est,X_train,y_train,cv=cv,scoring='f1',n_jobs=1); cvmean=float(scores.mean()); cvstd=float(scores.std()); best=est.fit(X_train,y_train); params=est.get_params()
    fitted[name]=best
    pred=best.predict(X_test); prob=best.predict_proba(X_test)[:,1] if hasattr(best,'predict_proba') else best.decision_function(X_test)
    row={'model':name,'cv_f1_mean':cvmean,'cv_f1_std':cvstd,'selected_params':str(params)}; row.update(metrics(y_test,pred,prob)); results.append(row)
res=pd.DataFrame(results).sort_values('cv_f1_mean',ascending=False)
print('\nTraining-only 5-fold CV and one held-out test evaluation per model:\n',res[['model','cv_f1_mean','cv_f1_std','accuracy','precision_malignant','recall_malignant','f1_malignant','roc_auc']].round(4).to_string(index=False))
print('\nChosen settings:\n',res[['model','selected_params']].to_string(index=False))
best_name=res.iloc[0]['model']; best=fitted[best_name]
# Out-of-fold training scores choose the threshold; test data remains untouched until this final application.
method='decision_function' if hasattr(best,'decision_function') else 'predict_proba'
oof=cross_val_predict(best,X_train,y_train,cv=cv,method=method,n_jobs=1)
if method=='predict_proba': oof=oof[:,1]
thresholds=np.unique(oof)
valid=[]
for t in thresholds:
    p=(oof>=t).astype(int); rec=recall_score(y_train,p,zero_division=0)
    if rec>=0.99: valid.append((precision_score(y_train,p,zero_division=0),rec,float(t)))
selected_precision,selected_recall,threshold=max(valid,key=lambda x:x[0])
test_score=best.predict_proba(X_test)[:,1] if hasattr(best,'predict_proba') else best.decision_function(X_test)
threshold_pred=(test_score>=threshold).astype(int)
print(f'\nBest CV model: {best_name}; OOF threshold={threshold:.6g}; OOF malignant recall={selected_recall:.4f}, precision={selected_precision:.4f}')
print('Thresholded held-out test metrics:',metrics(y_test,threshold_pred,test_score))
default_pred=best.predict(X_test)
default_cm=confusion_matrix(y_test,default_pred,labels=[0,1])
threshold_cm=confusion_matrix(y_test,threshold_pred,labels=[0,1])
print('Default confusion matrix [benign, malignant]:\n',default_cm)
print('Threshold confusion matrix [benign, malignant]:\n',threshold_cm)
print('Threshold vs default on test: precision change =', round(precision_score(y_test,threshold_pred,zero_division=0)-precision_score(y_test,default_pred,zero_division=0),4),
      '| false-negative change =',int(threshold_cm[1,0]-default_cm[1,0]),'| false-positive change =',int(threshold_cm[0,1]-default_cm[0,1]))
save_roc(y_test,test_score,FIG/'roc_curve.svg')
save_cm(confusion_matrix(y_test,best.predict(X_test),labels=[0,1]),FIG/'confusion_matrix_default.svg','Selected model — default operating point')
save_cm(confusion_matrix(y_test,threshold_pred,labels=[0,1]),FIG/'confusion_matrix_recall_threshold.svg','Selected model — OOF threshold')
# Fit the tuned logistic model on training data for an interpretable coefficient view.
lr_params=log_grid.best_params_
lr_interpret=Pipeline([('scale',StandardScaler()),('model',LogisticRegression(C=lr_params['model__C'],max_iter=3000,random_state=SEED))]).fit(X_train,y_train)
coef=lr_interpret.named_steps['model'].coef_[0]
top=pd.Series(coef,index=X.columns).reindex(pd.Series(coef,index=X.columns).abs().sort_values(ascending=False).index).head(12)
print('\nLargest absolute logistic coefficients (standardized inputs):\n',top.round(4).to_string())
# Correlation ablation is assessed with training-only CV. Greedy pruning keeps one feature per |r| > .95 group.
corr=X_train.corr().abs(); keep=[]
for col in X.columns:
    if all(corr.loc[col,k] <= 0.95 for k in keep): keep.append(col)
full_cv=cross_val_score(Pipeline([('scale',StandardScaler()),('model',LogisticRegression(C=1,max_iter=3000,random_state=SEED))]),X_train,y_train,cv=cv,scoring='f1',n_jobs=1)
reduced_cv=cross_val_score(Pipeline([('scale',StandardScaler()),('model',LogisticRegression(C=1,max_iter=3000,random_state=SEED))]),X_train[keep],y_train,cv=cv,scoring='f1',n_jobs=1)
print(f'\nCorrelation pruning |r|>0.95 retained {len(keep)}/{X.shape[1]} features.')
print(f'Fixed-C logistic CV F1: all={full_cv.mean():.4f}+/-{full_cv.std():.4f}; reduced={reduced_cv.mean():.4f}+/-{reduced_cv.std():.4f}')
print('\nFigures written to:',FIG)



