"""Targeted validation. Run from optimized with trusted local models only."""
import sys, json, csv, argparse, shutil, traceback, hashlib, platform
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path.cwd()))
import numpy as np, sklearn, joblib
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

import zipfile
from sklearn.linear_model import LinearRegression

def dump(f,x):
    f.write_text(json.dumps(x,indent=2,default=str),encoding='utf8')

def check(file,name,y,v,t):
    old={r['group']:r for r in read(file) if r['model']==name}
    assert 'all' in old
    for r in metrics(y,v,t,name):
        keys=['n','AAE','ARE','RMSE']
        np.testing.assert_allclose([r[k] for k in keys],[float(old[r['group']][k]) for k in keys],rtol=1e-7,atol=1e-9)

def analyze(ds,root,desktop):
    src=Path('results')/('optimized-'+ds+'-128')
    out=root/ds
    out.mkdir()
    cfg=json.loads((src/'config.json').read_text())
    a=SimpleNamespace(**cfg)
    a.data=desktop/(ds+'_ip.dat')
    if a.demo or not a.limit: raise ValueError('Expected capped real data')
    n,b=divmod(a.data.stat().st_size,8)
    if b: raise ValueError('Invalid data size')
    a.limit=min(a.limit,n)
    extra,tail=divmod(n-a.limit,a.window)
    print(ds,'available extra windows (reserved, not evaluated):',extra)
    h=hashlib.sha256()
    with a.data.open('rb') as f:
        left=a.limit*8
        while left:
            chunk=f.read(min(left,2**20))
            if not chunk: raise EOFError()
            h.update(chunk);left-=len(chunk)
    cfg.pop('data',None); cfg.pop('out',None)
    meta=dict(records=n,reserved_full_windows=extra,reserved_tail=tail,config=cfg,
              prefix_sha256=h.hexdigest(),model_sha256=sha(src/'model.joblib'),
              sklearn=sklearn.__version__,numpy=np.__version__,python=platform.python_version())
    dump(out/'manifest.json',meta)
    sets=run.prepare(a,out)
    if read(src/'windows.csv')!=read(out/'windows.csv'): raise ValueError('Original window statistics differ')
    m=joblib.load(src/'model.joblib')
    t=m['tau']
    val,test=[run.outputs(m,sets[k]) for k in ['val','test']]
    routing.optimize(val,test)
    for key in ['M0_CM','M1_MSE','M4_PSML','M8_adaptive_bound']:
        check(src/'metrics.csv',key,test[0],test[-1][key],t)
    print('Original metrics OK')
    z,zv,zt=[m['scaler'].transform(sets[k][0]) for k in ['train','val','test']]
    x,y=sets['train']
    s=x[:,-1]
    r=s-y
    qrows=[]
    for split,(xx,yy) in sets.items():
        for name,v in [('frequency',yy),('residual',xx[:,-1]-yy)]:
            qrows.append(dict(split=split,target=name,mean=v.mean(),std=v.std(),median=np.median(v),p90=np.quantile(v,.9),p99=np.quantile(v,.99),p999=np.quantile(v,.999),maximum=v.max()))
    run.save(out/'distribution.csv',qrows)
    lr=LinearRegression().fit(s[:,None],y)
    med=float(np.median(r))
    dump(out/'simple.json',dict(slope=lr.coef_[0],intercept=lr.intercept_,median_bias=med))
    nets={}
    hist=[]
    for label,cols,resid in [('direct1',[7],False),('residual1',[7],True),('residual8',list(range(8)),True)]:
        if label=='direct1':
            for prev in sorted(Path('results').glob('feature-study-*/'+ds),reverse=True):
                if not (prev/'SUCCESS.txt').exists() or not (prev/'F1_min.joblib').exists(): continue
                info=json.loads((prev/'manifest.json').read_text())
                if info.get('input_prefix_sha256')!=h.hexdigest() or info['hashes']['model.joblib']!=meta['model_sha256']: continue
                pkg=joblib.load(prev/'F1_min.joblib')
                net=pkg['net']
                check(prev/'metrics.csv','F1_min_MLP',test[0],run.predict(net,zt[:,cols]),t)
                nets[label]=(cols,net)
                meta['direct1_source']=prev.parent.name
                print('Verified and reused F1')
                break
            if label in nets: continue
        print('Training',label)
        target=r if resid else y
        if not np.any(target): raise ValueError('Zero residual everywhere; no residual model needed')
        net=run.fit_net(z[:,cols],target,zv[:,cols],val[1]-val[0] if resid else val[0],a,label,hist,False)
        nets[label]=(cols,net)
        run.save(out/'history.csv',hist)
    dump(out/'manifest.json',meta)
    joblib.dump(dict(scaler=m['scaler'],nets=nets,linear=lr,median=med,direct8=m['global_nets'][0]),out/'models.joblib')
    results=[]; bounds=[]; pairs=[]; windows=[]
    for split,block,zz in [('val',val,zv),('test',test,zt)]:
        yy,ss,_,_,_,p=block
        raw=dict(linear=lr.predict(ss[:,None]),median=ss-med,direct8=p['M1_MSE'],PSML=p['M4_PSML'])
        for label,(cols,net) in nets.items():
            v=run.predict(net,zz[:,cols])
            raw[label]=ss-v if label.startswith('residual') else v
        pred={'CM':ss}
        if split=='test': pred['M8']=p['M8_adaptive_bound']
        for name,v in raw.items():
            if not np.isfinite(v).all(): raise ValueError(name)
            clipped=np.clip(v,1,ss)
            pred[name]=v;pred[name+'_bound']=clipped
            gain=abs(v-yy)-abs(clipped-yy)
            if gain.min() < -1e-8: raise ValueError('Invalid projection')
            for group,idx in [('all',yy>0),('singleton',yy==1),('small_other',(yy>1)&(yy<t)),('large',yy>=t)]:
                if not idx.any(): continue
                for side,mask in [('lower',v<1),('upper',v>ss)]:
                    j=idx&mask
                    bounds.append(dict(split=split,model=name,group=group,side=side,n=int(idx.sum()),outside=int(j.sum()),rate=j.sum()/idx.sum(),AAE_gain=gain[j].sum()/idx.sum(),abs_saved=gain[j].sum()))
        for name,v in pred.items():
            results.extend(dict(split=split,**q) for q in metrics(yy,v,t,name))
            offset=0
            for w in read(out/'windows.csv'):
                if w['split']!=split: continue
                end=offset+int(w['flows'])
                windows.extend(dict(window=w['window'],split=split,**q) for q in metrics(yy[offset:end],v[offset:end],t,name))
                offset=end
            assert offset==len(yy)
        for dim in ['1','8']:
            for suffix in ['','_bound']:
                e=abs(pred['direct'+dim+suffix]-yy)-abs(pred['residual'+dim+suffix]-yy)
                for group,j in [('all',yy>0),('large',yy>=t),('small',yy<t)]:
                    if j.any(): pairs.append(dict(split=split,dim=dim,bounded=bool(suffix),group=group,AAE_gain=e[j].mean(),better=int((e[j]>1e-9).sum()),worse=int((e[j]<-1e-9).sum()),same=int((abs(e[j])<=1e-9).sum())))
        if split=='val':
            winner=min((k for k in pred if k!='PSML'),key=lambda k:abs(pred[k]-yy).mean())
            dump(out/'selection.json',dict(metric='validation overall AAE',winner=winner,candidates=[k for k in pred if k!='PSML']))
            print('Validation winner:',winner)
        else:
            for name,v in pred.items(): print(name,'AAE',round(abs(v-yy).mean(),6))
    for name,rows in [('metrics',results),('bounds',bounds),('paired',pairs),('by_window',windows)]:
        run.save(out/(name+'.csv'),rows)
    (out/'SUCCESS.txt').write_text(datetime.now().isoformat())

class Tee:
    def __init__(self,log): self.log=log
    def write(self,s):
        self.log.write(s); self.log.flush()
        sys.__stdout__.write(s); sys.__stdout__.flush()
    def flush(self): self.log.flush()

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--desktop',type=Path,default=Path.home()/'Desktop')
    parser.add_argument('--dataset',choices=['caida','mawi','both'],default='both')
    args=parser.parse_args()
    root=Path('results')/datetime.now().strftime('target-study-%Y%m%d-%H%M%S-%f')
    root.mkdir(parents=True)
    for path in [__file__,run.__file__,routing.__file__]: shutil.copy2(path,root)
    failed=False
    with (root/'run.log').open('w',encoding='utf8') as log,threadpool_limits(limits=1):
        sys.stdout=sys.stderr=Tee(log)
        try:
            for ds in (['caida','mawi'] if args.dataset=='both' else [args.dataset]):
                print(datetime.now(),ds)
                try: analyze(ds,root,args.desktop)
                except Exception:
                    traceback.print_exc()
                    failed=True
            print('FAILED' if failed else 'SUCCESS',datetime.now())
        finally: sys.stdout,sys.stderr=sys.__stdout__,sys.__stderr__
    with zipfile.ZipFile(str(root)+'.zip','w',zipfile.ZIP_DEFLATED) as archive:
        for f in root.rglob('*'):
            if f.suffix in {'.py','.log','.csv','.json','.txt'}: archive.write(f,f.relative_to(root))
    print('Summary ZIP:',root.resolve().as_posix()+'.zip')
    sys.exit(int(failed))
