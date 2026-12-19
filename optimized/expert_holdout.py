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
import zipfile

def dump(f,x):
    f.write_text(json.dumps(x,indent=2,default=str),encoding='utf8')

NAMES=['direct8','residual8','residual1','linear','median']
GRID=[.5,.55,.6,.7,.8,.9,.95,1.]
def infer(x,m,pkg,g):
    s=x[:,-1]
    z=m['scaler'].transform(x)
    prob=m['rf'].predict_proba(z)[:,1]
    l,h=[run.predict(net,z) for net in m['nets']]
    raw=dict(direct8=run.predict(m['global_nets'][0],z),linear=pkg['linear'].predict(s[:,None]),median=s-pkg['median'])
    for name,(idx,net) in pkg['nets'].items():
        v=run.predict(net,z[:,idx])
        raw[name]=s-v if name.startswith('residual') else v
    base=dict(CM=s,PSML=np.where(prob>.5,h,l),M8=np.clip(routing.mix(l,h,prob,g)[0],1,s))
    for name,v in raw.items():
        base[name]=v
        base[name+'_bound']=np.clip(v,1,s)
    if not all(np.isfinite(v).all() for v in [prob,*base.values()]): raise ValueError('Nonfinite prediction')
    return s,prob,raw,base

def apply(plan,batch,bound=True):
    s,p,raw,_=batch
    v=routing.mix(raw[plan['low']],raw[plan['high']],p,plan['gamma'])[0]
    return np.clip(v,1,s) if bound else v

def totals(y,v,t):
    e=abs(y-v)
    return dict(n=len(y),large=int((y>=t).sum()),abs_sum=e.sum(),rel_sum=(e/y).sum(),sq_sum=(e**2).sum(),large_sum=e[y>=t].sum())

def report(a):
    n=a['n']; b=a['large']
    l=a['large_sum']/b if b else np.nan
    s=(a['abs_sum']-a['large_sum'])/(n-b) if b<n else np.nan
    return dict(n=n,n_large=b,AAE=a['abs_sum']/n,small_AAE=s,large_AAE=l,MacroAAE=(s+l)/2,ARE=a['rel_sum']/n,RMSE=np.sqrt(a['sq_sum']/n))

def freeze(ds,root,args):
    out=root/ds;out.mkdir()
    src=Path('results')/('optimized-'+ds+'-128')
    prev=Path('results')/args.study/ds
    data=args.desktop/(ds+'_ip.dat')
    meta=json.loads((prev/'manifest.json').read_text())
    a=SimpleNamespace(**meta['config'])
    if a.limit!=10*a.window or a.demo or a.inspect: raise ValueError('Expected 10 original windows')
    if data.stat().st_size!=8*meta['records'] or meta['reserved_full_windows']<1: raise ValueError('Input size or holdout mismatch')
    if meta['sklearn']!=sklearn.__version__: raise ValueError('Use original sklearn version')
    with data.open('rb') as f:
        prefix=f.read(8*a.limit)
    if hashlib.sha256(prefix).hexdigest()!=meta['prefix_sha256'] or sha(src/'model.joblib')!=meta['model_sha256']:
        raise ValueError('Input prefix or original model mismatch')
    m=joblib.load(src/'model.joblib'); pkg=joblib.load(prev/'models.joblib')
    t=m['tau']
    gamma=float(read(src/'routing.csv')[0]['gamma'])
    data0=np.frombuffer(prefix,dtype='<u8').reshape(10,a.window)
    parts=[run.features(w,a.kib*64,a.seed) for w in data0[6:8]]
    x,y=[np.concatenate(col) for col in zip(*parts)]
    batch=infer(x,m,pkg,gamma)
    if not 0<(y>=t).sum()<len(y): raise ValueError('Missing validation class')
    old=[r for r in read(prev/'metrics.csv') if r['split']=='val' and r['group']=='all']
    if not set(NAMES+['PSML','direct1']).issubset({r['model'] for r in old}): raise ValueError('Missing validation metrics')
    for r in old:
        v=batch[3][r['model']] if r['model']!='PSML_bound' else np.clip(batch[3]['PSML'],1,batch[0])
        np.testing.assert_allclose(np.mean(abs(v-y)),float(r['AAE']),rtol=1e-7,atol=1e-9)
    print(ds,'validation checked:',len(old),'models')
    grid=[]
    for low in NAMES:
        for high in NAMES:
            for g in ([.5] if low==high else GRID):
                plan=dict(low=low,high=high,gamma=g)
                grid.append(dict(**plan,**report(totals(y,apply(plan,batch),t))))
    run.save(out/'validation_grid.csv',grid)
    plans={}
    for objective in ['AAE','MacroAAE']:
        for tag,group in [('single',[r for r in grid if r['low']==r['high']]),('hard',[r for r in grid if r['gamma']==.5]),('adaptive',grid)]:
            plans[tag+'_'+objective]=min(group,key=lambda r:(r[objective],r['low']!=r['high'],r['gamma'],r['low'],r['high']))
    lock=dict(dataset=ds,source=args.study,meta=meta,models_sha256=sha(prev/'models.joblib'),M8_gamma=gamma,tau=t,plans=plans,
              primary='adaptive_AAE vs single_AAE on pooled AAE',secondary='adaptive_MacroAAE vs single_MacroAAE on pooled MacroAAE',
              candidates=NAMES,thresholds=GRID,clip='after mixing',first_window=10,count=meta['reserved_full_windows'])
    dump(out/'locked.json',lock)
    for name,r in plans.items():print(ds,name,r['low'],r['high'],r['gamma'])
    return data,m,pkg,sha(out/'locked.json')

def evaluate(ds,root,state):
    out=root/ds
    data,m,pkg,digest=state
    if sha(out/'locked.json')!=digest: raise ValueError('Plan changed')
    lock=json.loads((out/'locked.json').read_text())
    a=SimpleNamespace(**lock['meta']['config']);t=lock['tau']
    rows=[];agg={};info=[]
    with data.open('rb') as f:
        f.seek(a.limit*8)
        for w in range(10,10+lock['count']):
            buf=f.read(a.window*8)
            if len(buf)!=a.window*8: raise EOFError()
            x,y=run.features(np.frombuffer(buf,dtype='<u8'),a.kib*64,a.seed)
            batch=infer(x,m,pkg,lock['M8_gamma'])
            s,p,_,base=batch
            pred=dict(base,PSML_bound=np.clip(base['PSML'],1,s))
            for name,r in lock['plans'].items():
                pred[name]=apply(r,batch)
                if name.startswith('adaptive'):
                    pred[name+'_raw']=apply(r,batch,False)
                    pred[name+'_same_pair_hard']=apply(dict(r,gamma=.5),batch)
            info.append(dict(window=w,n=len(y),large=int((y>=t).sum()),singletons=int((y==1).sum()),maximum=int(y.max()),sha256=hashlib.sha256(buf).hexdigest(),
                             TP=int(((p>.5)&(y>=t)).sum()),FP=int(((p>.5)&(y<t)).sum()),FN=int(((p<=.5)&(y>=t)).sum())))
            for name,v in pred.items():
                stat=totals(y,v,t)
                rows.append(dict(window=w,model=name,**report(stat)))
                if name not in agg: agg[name]=dict.fromkeys(stat,0)
                for k,val in stat.items(): agg[name][k]+=val
            print(ds,'window',w,'done')
            run.save(out/'windows.csv',info);run.save(out/'by_window.csv',rows)
    pooled=[dict(model=k,**report(v)) for k,v in agg.items()]
    run.save(out/'pooled.csv',pooled)
    comparisons=[]
    for metric in ['AAE','MacroAAE']:
        key='adaptive_'+metric
        for ref in ['single_'+metric,'hard_'+metric,key+'_same_pair_hard',key+'_raw','CM','PSML','M8']:
            def vals(k):return np.array([r[metric] for r in rows if r['model']==k])
            delta=vals(ref)-vals(key)
            delta=delta[np.isfinite(delta)]
            if not len(delta):continue
            gain=report(agg[ref])[metric]-report(agg[key])[metric]
            comparisons.append(dict(metric=metric,model=key,baseline=ref,pooled_gain=gain,mean_window_gain=delta.mean(),median_window_gain=np.median(delta),win=int((delta>1e-9).sum()),tie=int((abs(delta)<=1e-9).sum()),loss=int((delta< -1e-9).sum())))
    run.save(out/'comparisons.csv',comparisons)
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
    parser.add_argument('--study',required=True)
    args=parser.parse_args()
    root=Path('results')/datetime.now().strftime('expert-final-%Y%m%d-%H%M%S-%f')
    root.mkdir(parents=True)
    for path in [__file__,run.__file__,routing.__file__]:shutil.copy2(path,root)
    failed=False
    with (root/'run.log').open('w',encoding='utf8') as log,threadpool_limits(limits=1):
        sys.stdout=sys.stderr=Tee(log)
        try:
            print(datetime.now(),platform.python_version(),sklearn.__version__,np.__version__)
            states={ds:freeze(ds,root,args) for ds in ['caida','mawi']}
            dump(root/'freeze.json',{ds:v[-1] for ds,v in states.items()})
            print('BOTH LOCKED',datetime.now())
            for ds,state in states.items():evaluate(ds,root,state)
            print('SUCCESS',datetime.now())
        except Exception:
            traceback.print_exc();failed=True;print('FAILED')
        finally:sys.stdout,sys.stderr=sys.__stdout__,sys.__stderr__
    with zipfile.ZipFile(str(root)+'.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in root.rglob('*'):
            if f.is_file():z.write(f,f.relative_to(root))
    print('Summary ZIP:',str(root.resolve())+'.zip')
    sys.exit(int(failed))
