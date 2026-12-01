import argparse, csv, json, time
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline

MODELS = ['small','medium','large']
# Synthetic fixture only: costs and latencies are illustrative units, not measurements.
def fixture():
    rng=np.random.default_rng(42)
    templates=[('Translate {} into English',[.92,.95,.96]),('Summarize the article about {}',[.78,.91,.94]),('Explain the causes of {}',[.55,.83,.94]),('Prove a theorem about {}',[.18,.48,.85]),('Debug a concurrent program involving {}',[.25,.62,.91]),('Extract the name of {}',[.96,.97,.97]),('Write a poem about {}',[.75,.85,.89]),('Compare competing theories of {}',[.32,.68,.92])]
    rows=[]
    for i,(template,p) in enumerate(templates):
        for j in range(60):
            q=(rng.random()<np.array(p)).astype(float)
            rows.append(dict(prompt=template.format(f'topic {j}'),group=f'topic-{j}',category=str(i),quality=q.tolist(),cost=[1,3,9],latency=[1,2,5]))
    return rows

def load(path):
    rows=[json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()] if path else fixture()
    for r in rows:
        for key in ['quality','cost','latency']:
            a=np.asarray(r[key],float)
            if a.shape!=(3,) or not np.isfinite(a).all() or (a<0).any() or (key=='quality' and (a>1).any()): raise ValueError(f'Invalid {key}')
    return rows

def run(rows,seed=42,alpha=.04,beta=.02):
    prompts=np.array([r['prompt'] for r in rows]); groups=[r['group'] for r in rows]
    q,c,l=[np.array([r[k] for r in rows],float) for k in ['quality','cost','latency']]
    u=q-alpha*c-beta*l
    tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=seed).split(prompts,groups=groups))
    tr,va0=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=seed+1).split(prompts[tr],groups=np.array(groups)[tr])); # indices relative to outer training need remapping
    outer,_=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=seed).split(prompts,groups=groups)); tr=outer[tr]; va=outer[va0]
    assert not set(np.array(groups)[tr])&set(np.array(groups)[te])
    v=TfidfVectorizer(ngram_range=(1,2)); x=v.fit_transform(prompts[tr]); z=v.transform(prompts[te]); zv=v.transform(prompts[va]); y=u[tr].argmax(1)
    rng=np.random.default_rng(seed); n=len(te)
    choices={m:np.full(n,i) for i,m in enumerate(MODELS)}
    choices['random']=rng.integers(0,3,n); choices['length']=np.where(np.array([len(p.split()) for p in prompts[te]])>7,2,0)
    choices['oracle']=u[te].argmax(1)
    if len(set(y))>1: choices['classifier']=LogisticRegression(max_iter=1000).fit(x,y).predict(z)
    else: choices['classifier']=np.full(n,y[0])
    sim=cosine_similarity(z,x); nearest=np.argsort(sim,axis=1)[:,-5:]; choices['similarity']=u[tr][nearest].mean(1).argmax(1)
    for name,xx,zz in [('predictor',x,z),('unigram_only',None,None)]:
        if xx is None:
            vv=TfidfVectorizer(); xx=vv.fit_transform(prompts[tr]); zz=vv.transform(prompts[te])
        pred=Ridge().fit(xx,q[tr]).predict(zz)
        # Use training averages only; never use test outcome costs for routing.
        cc=c[tr].mean(0); ll=l[tr].mean(0)
        choices[name]=(pred-alpha*cc-beta*ll).argmax(1)
        if name=='predictor':
            choices['no_cost']=(pred-beta*ll).argmax(1); choices['no_latency']=(pred-alpha*cc).argmax(1); choices['quality_only']=pred.argmax(1)
    out=[]; idx=np.arange(n)
    for name,a in choices.items():
        vals=[q[te][idx,a],c[te][idx,a],l[te][idx,a],u[te][idx,a]]
        out.append(dict(seed=seed,alpha=alpha,beta=beta,router=name,n=n,quality=vals[0].mean(),cost=vals[1].mean(),latency=vals[2].mean(),utility=vals[3].mean(),regret=(u[te].max(1)-vals[3]).mean(),large_share=(a==2).mean()))
    return out

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data'); p.add_argument('--out',default='results/demo.csv'); a=p.parse_args(); rows=load(a.data)
    results=[r for seed in [42,43,44] for alpha in [0,.02,.04,.08] for r in run(rows,seed,alpha)]
    path=Path(a.out); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=results[0].keys()); w.writeheader(); w.writerows(results)
    print(f'{len(results)} evaluation rows saved to {path}')
if __name__=='__main__': main()
