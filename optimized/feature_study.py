"""Run from PSML/optimized with the original Python environment and trusted local models."""
import sys, json, csv, argparse, shutil, traceback, hashlib, platform
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path.cwd()))
import numpy as np, sklearn, joblib
from sklearn.base import clone
from sklearn.metrics import average_precision_score, f1_score
import run, routing
from threadpoolctl import threadpool_limits

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def metrics(y, v, t, name):
    for group,mask in [('all',y>0),('small',y<t),('large',y>=t),('near',(y>=t/2)&(y<=2*t))]:
        if mask.any():
            e=abs(v[mask]-y[mask])
            yield dict(model=name,group=group,n=int(mask.sum()),AAE=e.mean(),ARE=(e/y[mask]).mean(),RMSE=np.sqrt(np.mean(e**2)))

def score(y,p,t):
    return dict(AP=average_precision_score(y>=t,p),F1=f1_score(y>=t,p>.5,zero_division=0),Brier=np.mean((p-(y>=t))**2))

def study(src,data,out,fast,reps):
    out.mkdir()
    cfg=json.loads((src/'config.json').read_text())
    a=SimpleNamespace(**cfg)
    a.data=data
    if a.demo or not data.is_file(): raise ValueError('Check input .dat path')
    info=dict(config=cfg,input_file=data.name,source=str(src),python=platform.python_version(),
        numpy=np.__version__,sklearn=sklearn.__version__,joblib=joblib.__version__,repeats=reps,fast=fast,
        hashes={f.name:sha(f) for f in (src/'model.joblib',src/'metrics.csv',Path(run.__file__),Path(routing.__file__),Path(__file__))})
    with data.open('rb') as f:
        h=hashlib.sha256()
        left=a.limit*8 if a.limit else data.stat().st_size
        while left and (b:=f.read(min(left,1048576))):
            h.update(b); left-=len(b)
        info['input_prefix_sha256']=h.hexdigest()
    (out/'manifest.json').write_text(json.dumps(info,indent=2),encoding='utf8')
    print('Checking original windows and models...',flush=True)
    sets=run.prepare(a,out)
    old,new=read(src/'windows.csv'),read(out/'windows.csv')
    if len(old)!=len(new) or any(any(r[k]!=q[k] for k in r if k!='cm_aae') or not np.isclose(float(r['cm_aae']),float(q['cm_aae']),rtol=1e-9) for r,q in zip(old,new)):
        raise ValueError('Window mismatch. Check source and data.')
    m=joblib.load(src/'model.joblib')
    t=m['tau']
    val,test=[run.outputs(m,sets[k]) for k in ['val','test']]
    y,s,lo,hi,p,pred=test
    grid,route=routing.optimize(val,test)
    lookup={(name,r['group']):r for name,v in pred.items() for r in metrics(y,v,t,name)}
    prior=read(src/'metrics.csv')
    if set(lookup)!={(r['model'],r['group']) for r in prior}: raise ValueError('Model/group mismatch')
    for r in prior:
        q=lookup[r['model'],r['group']]
        np.testing.assert_allclose([q[k] for k in ('n','AAE','ARE','RMSE')],[float(r[k]) for k in ('n','AAE','ARE','RMSE')],rtol=1e-7,atol=1e-9)
    print('Verified',len(prior),'original metric rows')
    g=min(grid,key=lambda r:(r['val_AAE'],r['blend_fraction'],r['gamma']))['gamma']
    pred['M6_independent'],mask=routing.mix(lo,hi,p,g)
    pred['M5_bound']=np.clip(pred['M5_soft'],1,s)
    pred['M1_bound']=np.clip(pred['M1_MSE'],1,s)
    run.save(out/'selection.csv',[dict(**route[0],gamma_unbounded=g,unbounded_blended=int(mask.sum()))])
    run.save(out/'grid.csv',grid)
    rows=[]
    for base,other in [('M4_PSML','M6_adaptive'),('M7_bound_only','M8_adaptive_bound'),('M4_PSML','M7_bound_only'),('M6_adaptive','M8_adaptive_bound'),('M4_PSML','M6_independent'),('M1_MSE','M1_bound')]:
        delta=abs(pred[base]-y)-abs(pred[other]-y)
        rows.append(dict(base=base,variant=other,AAE_reduction=delta.mean(),better=int((delta>1e-10).sum()),worse=int((delta< -1e-10).sum()),unchanged=int((abs(delta)<=1e-10).sum())))
    run.save(out/'paired.csv',rows)
    rows=[]
    for split,block in [('val',val),('test',test)]:
        yy,ss,l,h,pp,pr=block
        bins=np.searchsorted([.6,.7,.8,.9],np.maximum(pp,1-pp),side='right')
        for i in range(5):
            j=bins==i
            if j.any():
                rows.append(dict(split=split,lower=(5+i)/10,upper=(6+i)/10,n=int(j.sum()),accuracy=np.mean((pp[j]>.5)==(yy[j]>=t)),expert_gap=abs(h[j]-l[j]).mean(),hard_AAE=abs(pr['M4_PSML'][j]-yy[j]).mean(),soft_AAE=abs((1-pp[j])*l[j]+pp[j]*h[j]-yy[j]).mean()))
    run.save(out/'confidence.csv',rows)
    labels=['c1','c2','c3','c4','r_mean','r_var','r_median','cm_min']
    z,zv,zt=[m['scaler'].transform(sets[k][0]) for k in ['train','val','test']]
    yt,yv=sets['train'][1],sets['val'][1]
    rf=m['rf']
    run.save(out/'rf_impurity.csv',[dict(feature=k,importance=v) for k,v in zip(labels,rf.feature_importances_)])
    print('Validation permutation importance...',flush=True)
    probs=val[4]
    target=yv>=t
    ap=average_precision_score(target,probs)
    base=abs(val[-1]['M1_MSE']-yv).mean()
    perm=[]
    for i in range(reps):
        order=np.random.default_rng(a.seed+1000+i).permutation(len(yv))
        for name,cols in [(k,[j]) for j,k in enumerate(labels)]+[('stats_joint',[4,5,6]),('counters_joint',[0,1,2,3])]:
            v=zv.copy()
            v[:,cols]=zv[order][:,cols]
            pp=rf.predict_proba(v)[:,1]
            err=abs(run.predict(m['global_nets'][0],v)-yv).mean()
            perm.append(dict(feature=name,repeat=i,RF_AP_drop=ap-average_precision_score(target,pp),MLP_AAE_increase=err-base))
        print('Permutation',i+1,'/',reps,flush=True)
        run.save(out/'permutation.csv',perm)
    summary=[]
    for name in dict.fromkeys(r['feature'] for r in perm):
        row=dict(feature=name)
        for k in ['RF_AP_drop','MLP_AAE_increase']:
            values=[r[k] for r in perm if r['feature']==name]
            row[k]=np.mean(values); row[k+'_std']=np.std(values)
        summary.append(row)
    run.save(out/'importance.csv',summary)
    groups={'F8_full':list(range(8)),'F1_min':[7],'F4_raw':[0,1,2,3],'F5_raw_min':[0,1,2,3,7]}
    scores=[]
    for name,cols in groups.items():
        if name=='F8_full':
            prob=p
            reg=pred['M1_MSE']
        elif fast: continue
        else:
            print('Fitting',name,flush=True)
            clf=clone(rf).fit(z[:,cols],yt>=t)
            prob=clf.predict_proba(zt[:,cols])[:,1]
            hist=[]
            net=run.fit_net(z[:,cols],yt,zv[:,cols],yv,a,name,hist,False)
            reg=run.predict(net,zt[:,cols])
            run.save(out/(name+'_history.csv'),hist)
            joblib.dump(dict(columns=cols,scaler=m['scaler'],rf=clf,net=net,tau=t),out/(name+'.joblib'))
            pred[name+'_MLP']=reg
            pred[name+'_gate']=np.where(prob>.5,hi,lo)
        scores.append(dict(features=name,columns=' '.join(labels[j] for j in cols),**score(y,prob,t),MLP_AAE=abs(reg-y).mean(),gate_AAE=abs(np.where(prob>.5,hi,lo)-y).mean()))
        run.save(out/'features.csv',scores)
    print('gamma with/without bounds:',route[0]['gamma'],g)
    for r in scores: print(r)
    run.evaluate(y,pred,t,out)
    (out/'SUCCESS.txt').write_text(datetime.now().isoformat())

class Tee:
    def __init__(self,log): self.log=log
    def write(self,s):
        self.log.write(s); self.log.flush()
        sys.__stdout__.write(s); sys.__stdout__.flush()
    def flush(self): self.log.flush()

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--fast',action='store_true',help='Skip reduced-feature refitting')
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--desktop',type=Path,default=Path.home()/'Desktop')
    parser.add_argument('--dataset',choices=['caida','mawi','both'],default='both')
    args=parser.parse_args()
    if args.repeats<1: parser.error('repeats must be positive')
    root=Path('results')/datetime.now().strftime('feature-study-%Y%m%d-%H%M%S-%f')
    root.mkdir(parents=True)
    for path in [__file__,run.__file__,routing.__file__]: shutil.copy2(path,root)
    failed=False
    with (root/'run.log').open('w',encoding='utf8') as log,threadpool_limits(limits=1):
        sys.stdout=sys.stderr=Tee(log)
        try:
            print('Output:',root.resolve(),sys.argv)
            for dataset in (['caida','mawi'] if args.dataset=='both' else [args.dataset]):
                print(datetime.now(),dataset)
                try: study(Path('results')/('optimized-'+dataset+'-128'),args.desktop/(dataset+'_ip.dat'),root/dataset,args.fast,args.repeats)
                except Exception:
                    traceback.print_exc()
                    failed=True
            print('FAILED' if failed else 'SUCCESS',root.resolve())
        finally: sys.stdout,sys.stderr=sys.__stdout__,sys.__stderr__
    sys.exit(int(failed))
