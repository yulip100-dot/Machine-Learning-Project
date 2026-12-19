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

from sklearn.linear_model import LinearRegression
from statistics import mean,stdev
SEEDS=[42,123,2026]
DS=['caida','mawi']

def load(f):return json.loads(f.read_text(encoding='utf8'))

def fit(ds,root,seed,ref,data):
    out=root/ds
    out.mkdir(exist_ok=True)
    meta=load(ref/ds/'locked.json')['meta']
    meta['config']['seed']=seed
    a=SimpleNamespace(**meta['config'],data=data)
    if (out/'ready.json').exists():
        ready=load(out/'ready.json')
        if ready!=[sha(out/'locked.json'),sha(out/'models.joblib')]:raise ValueError('Checkpoint changed')
        m,pkg=joblib.load(out/'models.joblib')
        print('Resuming',ds,seed)
        return data,m,pkg,ready[0]
    print('Training',ds,seed,datetime.now())
    sets=run.prepare(a,out)
    m=run.train(sets,a,out)
    t=m['tau']
    val=run.outputs(m,sets['val'])
    gamma,search=routing.select(val)
    run.save(out/'M8_grid.csv',search)
    x,yt=sets['train'];xv,y=sets['val']
    z=m['scaler'].transform(x);zv=m['scaler'].transform(xv)
    s=x[:,-1];r=s-yt
    nets={};hist=[]
    for label,cols,resid in [('direct1',[7],False),('residual1',[7],True),('residual8',list(range(8)),True)]:
        print('Fitting',label)
        net=run.fit_net(z[:,cols],r if resid else yt,zv[:,cols],xv[:,-1]-y if resid else y,a,label,hist,False)
        nets[label]=(cols,net)
    run.save(out/'extra_history.csv',hist)
    pkg=dict(nets=nets,median=float(np.median(r)),linear=LinearRegression().fit(s[:,None],yt))
    joblib.dump((m,pkg),out/'models.joblib')
    batch=infer(xv,m,pkg,gamma)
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
    lock=dict(dataset=ds,source='seed_stability',meta=meta,models_sha256=sha(out/'models.joblib'),M8_gamma=gamma,tau=t,plans=plans,
              primary='adaptive_AAE vs single_AAE on pooled AAE',secondary='adaptive_MacroAAE vs single_MacroAAE on pooled MacroAAE',
              candidates=NAMES,thresholds=GRID,clip='after mixing',first_window=10,count=meta['reserved_full_windows'])
    dump(out/'locked.json',lock)
    for name,r in plans.items():print(ds,name,r['low'],r['high'],r['gamma'])
    dump(out/'ready.json',[sha(out/'locked.json'),sha(out/'models.joblib')])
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

def summarize(root):
    rows=[];scores=[];choices=[];pairs=[]
    for ds in DS:
        models=[]
        for seed in SEEDS:
            out=root/str(seed)/ds
            if not (out/'SUCCESS.txt').exists():raise ValueError('Incomplete evaluation')
            if read(out/'windows.csv')==[]:raise ValueError('No windows')
            ids=[(r['window'],r['sha256'],r['n'],r['large']) for r in read(out/'windows.csv')]
            if seed==42: original=ids
            if ids!=original:raise ValueError('Holdout differs across seeds')
            pool=read(out/'pooled.csv')
            if seed==42: models=[r['model'] for r in pool]
            if set(models)!={r['model'] for r in pool}:raise ValueError('Model mismatch')
            rows.extend(dict(dataset=ds,seed=seed,**r) for r in pool)
            for name,r in load(out/'locked.json')['plans'].items():
                choices.append(dict(dataset=ds,seed=seed,model=name,**r))
        for name in models:
            for metric in ['AAE','MacroAAE','large_AAE','small_AAE','RMSE','ARE']:
                v=[float(r[metric]) for r in rows if r['dataset']==ds and r['model']==name]
                scores.append(dict(dataset=ds,model=name,metric=metric,mean=mean(v),sample_sd=stdev(v),**{'seed_'+str(k):x for k,x in zip(SEEDS,v)}))
        for obj in ['AAE','MacroAAE']:
            key='adaptive_'+obj
            for base in ['single_'+obj,'hard_'+obj,'PSML','M8','CM']:
                for metric in [obj,'large_AAE']:
                    def seq(name):return np.array([float(r[metric]) for r in rows if r['dataset']==ds and r['model']==name])
                    diff=seq(base)-seq(key)
                    pairs.append(dict(dataset=ds,model=key,metric=metric,baseline=base,mean_gain=mean(diff),sample_sd=stdev(diff),wins=int((diff>1e-9).sum()),ties=int((abs(diff)<=1e-9).sum()),**{'gain_'+str(k):x for k,x in zip(SEEDS,diff)}))
                    if metric==obj and base=='single_'+obj:print(ds,obj,'paired gains',diff)
    for key,records in [('per_seed',rows),('summary',scores),('selection',choices),('paired',pairs)]:run.save(root/(key+'.csv'),records)

def main(root,desktop):
    ref=root/'42'
    src=Path('results')/REF
    if not src.is_dir() and not src.with_suffix('.zip').exists():raise FileNotFoundError('Restore original '+REF+' folder or zip to results')
    for path in [__file__,run.__file__,routing.__file__]:
        dest=root/Path(path).name
        if dest.exists() and sha(dest)!=sha(Path(path)):raise ValueError('Code changed during resume')
        shutil.copy2(path,dest)
    for name in ['freeze.json']+[d+'/'+k for d in DS for k in ('locked.json','pooled.csv','windows.csv','by_window.csv','SUCCESS.txt','comparisons.csv')]:
        f=ref/name;f.parent.mkdir(exist_ok=True,parents=True)
        if src.is_dir():b=(src/name).read_bytes()
        else:
            with zipfile.ZipFile(src.with_suffix('.zip')) as z:b=z.read(name)
        f.write_bytes(b)
    inputs={}
    for ds in DS:
        lock=load(ref/ds/'locked.json');meta=lock['meta'];cfg=meta['config']
        if sha(ref/ds/'locked.json')!=load(ref/'freeze.json')[ds] or cfg['seed']!=42 or lock['candidates']!=NAMES or lock['thresholds']!=GRID:raise ValueError('Reference mismatch')
        if sklearn.__version__!=meta['sklearn'] or np.__version__!=meta['numpy']:raise ValueError('Use the original virtual environment')
        path=desktop/(ds+'_ip.dat');inputs[ds]=path
        if path.stat().st_size!=meta['records']*8:raise ValueError('Wrong file length')
        with path.open('rb') as f:
            if hashlib.sha256(f.read(cfg['limit']*8)).hexdigest()!=meta['prefix_sha256']:raise ValueError('Input mismatch')
            for row in read(ref/ds/'windows.csv'):
                if hashlib.sha256(f.read(cfg['window']*8)).hexdigest()!=row['sha256']:raise ValueError('Window mismatch')
        print(ds,'reference and data verified')
    for seed in SEEDS[1:]:
        out=root/str(seed);out.mkdir(exist_ok=True)
        states={ds:fit(ds,out,seed,ref,inputs[ds]) for ds in DS}
        dump(out/'freeze.json',{ds:v[-1] for ds,v in states.items()})
        print(seed,'BOTH LOCKED',datetime.now())
        for ds,state in states.items():
            if not (out/ds/'SUCCESS.txt').exists():evaluate(ds,out,state)
        del states,state
    summarize(root)
    (root/'SUCCESS.txt').write_text(datetime.now().isoformat())

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--desktop',type=Path,default=Path.home()/'Desktop')
    parser.add_argument('--reference',required=True,help='Seed 42 expert-final directory name inside results')
    args=parser.parse_args()
    REF=args.reference
    pending=sorted(p for p in Path('results').glob('seed-study-*') if p.is_dir() and not (p/'SUCCESS.txt').exists())
    root=pending[-1] if pending else Path('results')/datetime.now().strftime('seed-study-%Y%m%d-%H%M%S-%f')
    root.mkdir(exist_ok=True,parents=True)
    failed=False
    with (root/'run.log').open('a',encoding='utf8') as log,threadpool_limits(limits=1):
        sys.stdout=sys.stderr=Tee(log)
        try:
            print(root,datetime.now(),platform.python_version(),sklearn.__version__,np.__version__)
            main(root,args.desktop)
            print('SUCCESS',datetime.now())
        except Exception:
            traceback.print_exc();failed=True;print('FAILED')
        finally:sys.stdout,sys.stderr=sys.__stdout__,sys.__stderr__
    with zipfile.ZipFile(str(root)+'.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in root.rglob('*'):
            if f.suffix in ['.csv','.py','.json','.log','.txt']:z.write(f,f.relative_to(root))
    print('Summary ZIP:',root.resolve().as_posix()+'.zip')
    sys.exit(int(failed))
