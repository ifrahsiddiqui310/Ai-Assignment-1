from pathlib import Path
import html, json, re, time
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score, precision_score, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier

SEED=42
BASE=Path(__file__).resolve().parent
DATA=BASE/'data'/'Womens Clothing E-Commerce Reviews.csv'
FIG=BASE/'figures'; FIG.mkdir(exist_ok=True)

def svg_start(title,width=820,height=440):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">','<rect width="100%" height="100%" fill="white"/>',f'<text x="{width/2}" y="26" text-anchor="middle" font-family="Arial" font-size="18">{html.escape(title)}</text>']
def save_bar(labels,values,title,xlabel,path):
    s=svg_start(title); x0=105; y0=365; hmax=285; vmax=max(values) or 1; bw=min(88,600/len(labels))
    for i,(lab,v) in enumerate(zip(labels,values)):
        h=hmax*v/vmax; x=x0+i*(600/len(labels)); y=y0-h
        s += [f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{h:.1f}" fill="#4477AA"/>',f'<text x="{x+bw/2:.1f}" y="{y-5:.1f}" text-anchor="middle" font-family="Arial" font-size="11">{v:.1f}</text>',f'<text x="{x+bw/2:.1f}" y="385" text-anchor="middle" font-family="Arial" font-size="11">{html.escape(str(lab))}</text>']
    s += ['<line x1="95" y1="365" x2="735" y2="365" stroke="black"/>',f'<text x="410" y="425" text-anchor="middle" font-family="Arial" font-size="13">{html.escape(xlabel)}</text>','</svg>']; path.write_text('\n'.join(s),encoding='utf-8')
def save_hist(values,title,xlabel,path):
    arr=np.asarray(values); bins=np.linspace(float(arr.min()),float(arr.max()),16); counts,_=np.histogram(arr,bins)
    s=svg_start(title); x0,y0,w,h=95,365,640,290; m=max(counts) or 1
    for i,c in enumerate(counts):
        bw=w/len(counts); bh=h*c/m; s.append(f'<rect x="{x0+i*bw:.1f}" y="{y0-bh:.1f}" width="{bw-1:.1f}" height="{bh:.1f}" fill="#66A182"/>')
    s += [f'<line x1="{x0}" y1="{y0}" x2="{x0+w}" y2="{y0}" stroke="black"/>',f'<text x="410" y="420" text-anchor="middle" font-family="Arial">{html.escape(xlabel)}</text>','<text x="20" y="220" transform="rotate(-90 20 220)" text-anchor="middle" font-family="Arial">Reviews</text>','</svg>']; path.write_text('\n'.join(s),encoding='utf-8')
def save_cm(cm,path):
    s=svg_start('B3 selected combined model: 5-class test confusion matrix',600,560); x0,y0,cell=165,70,70; vmax=max(1,int(cm.max()))
    for i in range(5):
        s.append(f'<text x="{x0-15}" y="{y0+i*cell+43}" text-anchor="end" font-family="Arial" font-size="12">{i+1}</text>')
        s.append(f'<text x="{x0+i*cell+35}" y="{y0+5*cell+18}" text-anchor="middle" font-family="Arial" font-size="12">{i+1}</text>')
        for j in range(5):
            v=int(cm[i,j]); shade=255-int(175*v/vmax)
            s += [f'<rect x="{x0+j*cell}" y="{y0+i*cell}" width="{cell}" height="{cell}" fill="rgb({shade},{shade},255)" stroke="white"/>',f'<text x="{x0+j*cell+35}" y="{y0+i*cell+41}" text-anchor="middle" font-family="Arial" font-size="14">{v}</text>']
    s += ['<text x="340" y="510" text-anchor="middle" font-family="Arial">Predicted rating</text>','<text x="40" y="245" transform="rotate(-90 40 245)" text-anchor="middle" font-family="Arial">True rating</text>','</svg>']; path.write_text('\n'.join(s),encoding='utf-8')

def redact(text):
    text=re.sub(r'[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}','[EMAIL]',str(text))
    text=re.sub(r'(?<!\w)(?:\+?\d[\d ().-]{7,}\d)(?!\w)','[PHONE]',text)
    return text

def model(kind,weight):
    if kind=='Logistic Regression': return LogisticRegression(C=1,max_iter=500,tol=1e-3,class_weight=weight,solver='lbfgs',random_state=SEED)
    if kind=='Linear SVM': return LinearSVC(C=1,class_weight=weight,random_state=SEED,dual='auto')
    return RandomForestClassifier(n_estimators=120,max_depth=28,min_samples_leaf=2,max_features='sqrt',class_weight=weight,random_state=SEED,n_jobs=1)

def pipeline(kind,weight,feature_set='combined'):
    num=['Age','feedback_log','review_length']; cat=['Division Name','Department Name','Class Name']
    pieces=[]
    if feature_set in ('combined','text-only'):
        pieces.append(('text',TfidfVectorizer(ngram_range=(1,2),max_features=8000,min_df=2,sublinear_tf=True), 'Review'))
    if feature_set in ('combined','structured-only'):
        pieces.append(('numeric',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),num))
        pieces.append(('category',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore'))]),cat))
    prep=ColumnTransformer(pieces, remainder='drop',sparse_threshold=1.0)
    return Pipeline([('features',prep),('classifier',model(kind,weight))])

def score(y,pred):
    return {'accuracy':float(accuracy_score(y,pred)),'macro_f1':float(f1_score(y,pred,average='macro',zero_division=0)),'weighted_f1':float(f1_score(y,pred,average='weighted',zero_division=0)),'ordinal_mae':float(mean_absolute_error(y,pred))}

start=time.time(); raw=pd.read_csv(DATA)
required=['Age','Title','Review Text','Rating','Positive Feedback Count','Division Name','Department Name','Class Name','Recommended IND']
missing=[c for c in required if c not in raw.columns]
if missing: raise ValueError(f'Missing expected columns: {missing}')
initial=len(raw)
valid=raw['Review Text'].fillna('').astype(str).str.strip().ne('')
df=raw.loc[valid].copy().reset_index(drop=True)
df['Title']=df['Title'].fillna('').astype(str).str.strip()
df['Review Text']=df.apply(lambda r: (r['Title']+' '+str(r['Review Text']).strip()).strip(),axis=1)
df['review_length']=df['Review Text'].str.split().str.len()
df['feedback_log']=np.log1p(df['Positive Feedback Count'].astype(float))
print('Raw shape:',raw.shape,'| removed empty review text:',initial-len(df),'| cleaned samples:',len(df))
print('Ratings:',df['Rating'].value_counts().sort_index().to_dict(),'| missing values after text cleanup:',int(df[required].isna().sum().sum()))
print('Leakage check: Recommended IND is explicitly excluded; model feature columns are review, Age, log1p feedback, review length, and product category fields.')
print('Text length by rating (tokens), quartiles:\n',df.groupby('Rating')['review_length'].quantile([0,.25,.5,.75,1]).unstack().round(1).to_string())
print('Age summary:\n',df['Age'].describe().round(1).to_string())
print('Rating by department (mean):\n',df.groupby('Department Name',dropna=False)['Rating'].mean().round(3).to_string())
counts=df['Rating'].value_counts().sort_index(); save_bar([str(i) for i in counts.index],counts.values.tolist(),'Rating distribution','Rating (stars)',FIG/'rating_distribution.svg')
means=df.groupby('Rating')['review_length'].mean(); save_bar([str(i) for i in means.index],means.round(1).tolist(),'Mean review length by rating','Rating (stars)',FIG/'review_length_by_rating.svg')
save_hist(df['Age'],'Reviewer age distribution','Age (years)',FIG/'age_distribution.svg')
deps=df.groupby('Department Name',dropna=False)['Rating'].mean().sort_index(); save_bar([str(x)[:12] for x in deps.index],deps.round(2).tolist(),'Mean rating by department','Department',FIG/'rating_by_department.svg')

# Only predictors are assembled here; target proxy Recommended IND and item/customer identifiers are not used.
features=pd.DataFrame({'Review':df['Review Text'],'Age':df['Age'].astype(float),'feedback_log':df['feedback_log'],'review_length':df['review_length'].astype(float),'Division Name':df['Division Name'],'Department Name':df['Department Name'],'Class Name':df['Class Name']})
y=df['Rating'].astype(int)
assert 'Recommended IND' not in features.columns and features.shape[1]==7
X_train,X_temp,y_train,y_temp=train_test_split(features,y,test_size=.30,stratify=y,random_state=SEED)
X_val,X_test,y_val,y_test=train_test_split(X_temp,y_temp,test_size=.50,stratify=y_temp,random_state=SEED)
assert set(X_train.index).isdisjoint(X_val.index) and set(X_train.index).isdisjoint(X_test.index) and set(X_val.index).isdisjoint(X_test.index)
print(f'\nStratified split (seed {SEED}): train={len(X_train)}, validation={len(X_val)}, test={len(X_test)}; index sets disjoint.')

specs=[('Logistic Regression',None),('Logistic Regression','balanced'),('Linear SVM',None),('Linear SVM','balanced'),('Random Forest','balanced_subsample')]
validation=[]; fitted={}
for kind,weight in specs:
    name=f'{kind} (class_weight={weight})'; pipe=pipeline(kind,weight)
    pipe.fit(X_train,y_train); pred=pipe.predict(X_val); m=score(y_val,pred)
    validation.append({'model':name,**m}); fitted[(kind,weight)]=pipe
    print('Validation:',name,{k:round(v,4) for k,v in m.items()})
val_table=pd.DataFrame(validation).sort_values('macro_f1',ascending=False)
selected_name=val_table.iloc[0]['model']; selected=next((k,w) for k,w in specs if f'{k} (class_weight={w})'==selected_name)
print('\nSelected using validation macro-F1 only:',selected_name)

# The held-out test is now used for final comparison; it did not influence selection.
test_rows=[]; test_preds={}
for kind,weight in specs:
    name=f'{kind} (class_weight={weight})'; pipe=fitted[(kind,weight)]; pred=pipe.predict(X_test); test_preds[(kind,weight)]=pred
    test_rows.append({'model':name,**score(y_test,pred)})
print('\nFinal test results for validation-compared models:\n',pd.DataFrame(test_rows).round(4).to_string(index=False))

# Mandatory ablation: same held-out test records, transformations fitted on training records only.
ablations=[]; ablation_preds={}
for subset in ['structured-only','text-only','combined']:
    if subset=='combined': pipe=fitted[selected]
    else:
        pipe=pipeline(selected[0],selected[1],subset); pipe.fit(X_train,y_train)
    pred=pipe.predict(X_test); ablation_preds[subset]=pred; ablations.append({'features':subset,**score(y_test,pred)})
print('\nMandatory feature ablation (identical test split):\n',pd.DataFrame(ablations).round(4).to_string(index=False))
cm=confusion_matrix(y_test,ablation_preds['combined'],labels=[1,2,3,4,5]); save_cm(cm,FIG/'confusion_matrix_5class.svg')
print('Combined model 5x5 confusion matrix, labels 1..5:\n',cm)
print('Per-class recall for ratings 1..5:',recall_score(y_test,ablation_preds['combined'],labels=[1,2,3,4,5],average=None,zero_division=0).round(4).tolist())

# Reframe labels: negative=1-2, neutral=3, positive=4-5.
map3={1:0,2:0,3:1,4:2,5:2}; y3=y.map(map3); y3_train=y3.loc[y_train.index]; y3_test=y3.loc[y_test.index]
pipe3=pipeline(selected[0],selected[1]); pipe3.fit(X_train,y3_train); pred3=pipe3.predict(X_test)
print('\n3-class metrics (negative=0, neutral=1, positive=2):',score(y3_test,pred3))
print('3-class confusion matrix:\n',confusion_matrix(y3_test,pred3,labels=[0,1,2]))

# Show three masked misclassified test examples from the combined model.
wrong=np.flatnonzero(ablation_preds['combined']!=y_test.to_numpy())
print('\nMasked misclassified examples (first three available):')
for j,i in enumerate(wrong[:3],1):
    text=redact(X_test.iloc[i]['Review'])[:280].replace('\n',' ')
    print(f'{j}. true={int(y_test.iloc[i])}, predicted={int(ablation_preds["combined"][i])}, text={text}')
print(f'\nHardware: local CPU; wall time for training/evaluation: {time.time()-start:.1f} seconds.')
print('Figures written to:',FIG)
