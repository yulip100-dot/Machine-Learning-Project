"""CPU experiments on ordered, eight-byte source/destination records."""
import argparse
import copy
import csv
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_fscore_support
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler
from threadpoolctl import threadpool_limits


def save(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def features(records, width, seed):
    # A weighted increment per distinct pair is exact for additive CM.
    keys, y = np.unique(records, return_counts=True)
    rng = np.random.default_rng(seed)
    x = np.empty((len(keys), 4), dtype=np.float64)
    for j in range(4):
        z = keys.astype(np.uint64) ^ rng.bit_generator.random_raw()
        z = (z ^ (z >> 30)) * np.uint64(0xbf58476d1ce4e5b9)
        z = (z ^ (z >> 27)) * np.uint64(0x94d049bb133111eb)
        h = ((z ^ (z >> 31)) % width).astype(np.int64)
        counts = np.zeros(width, dtype=np.uint32)
        np.add.at(counts, h, y.astype(np.uint32))
        assert counts.sum() == len(records)
        x[:, j] = counts[h]
    s = x.min(axis=1)
    assert np.all(s >= y)
    r = (x - s[:, None]) / (s[:, None] + 1)
    return np.column_stack((x, r.mean(1), r.var(1), np.median(r, axis=1), s)), y


def prepare(a, out):
    if a.demo:
        rng = np.random.default_rng(a.seed)
        data = rng.zipf(1.45, 120000).astype('<u8')
    else:
        size = a.data.stat().st_size
        if not size or size % 8:
            raise ValueError('Expected nonempty file with length divisible by 8')
        data = np.memmap(a.data, mode='r', dtype='<u8')
        if a.limit:
            data = data[:a.limit]
    n = len(data) // a.window
    if n < 5:
        raise ValueError('Need >=5 full windows. Decrease --window or increase --limit.')
    cut, end = 3*n//5, 4*n//5
    sets = {s: [] for s in ('train', 'val', 'test')}
    rows = []
    for i in range(n):
        split = 'train' if i < cut else 'val' if i < end else 'test'
        x, y = features(data[i*a.window:(i+1)*a.window], a.kib*64, a.seed)
        rows.append(dict(window=i, split=split, packets=int(y.sum()), flows=len(y),
                         singleton=int((y == 1).sum()), maximum=int(y.max()),
                         ge100=int((y>=100).sum()), ge1000=int((y>=1000).sum()),
                         ge10000=int((y>=10000).sum()), cm_aae=float(np.mean(x[:, -1]-y))))
        sets[split].append((x,y))
    save(out/'windows.csv', rows)
    print('Full windows:', n, 'unused tail records within limit:', len(data)%a.window)
    return {s: tuple(np.concatenate(col) for col in zip(*v)) for s,v in sets.items()}


def fit_net(x, y, xv, yv, a, group, history, weighted=True):
    # Scale target units with training labels only. Weights use original counts.
    scale = np.sqrt(np.mean(y.astype(float)**2))
    model = MLPRegressor(hidden_layer_sizes=(64,64), activation='relu', solver='adam',
                         alpha=0, batch_size=min(512,len(y)), learning_rate_init=.001,
                         random_state=a.seed)
    best, state, stale = np.inf, None, 0
    weights = np.sqrt(1+y) if weighted else np.ones(len(y))
    for epoch in range(a.epochs):
        model.partial_fit(x, y/scale, sample_weight=weights)
        error = model.predict(xv)*scale-yv
        loss = float(np.mean(error**2 * (np.sqrt(1+yv) if weighted else 1)))
        history.append(dict(group=group, epoch=epoch+1, val_loss=loss))
        if loss < best:
            best, state, stale = loss, copy.deepcopy(model), 0
        else:
            stale += 1
            if stale >= 10:
                break
    if state is None:
        raise ValueError('No finite validation loss')
    return state, scale


def predict(net,x):
    return net[0].predict(x)*net[1]


def train(sets, a, out):
    x,y = sets['train']
    xv,yv = sets['val']
    tau = a.tau or max(2,int(np.quantile(y,.99,method='higher')))
    b, bv = y>=tau, yv>=tau
    print('Threshold:',tau,'large samples train/val:',b.sum(),bv.sum())
    if min(b.sum(),(~b).sum(),bv.sum(),(~bv).sum()) < 1:
        raise ValueError('Missing group in train/val. Inspect windows.csv and set --tau.')
    if b.sum()<100 or bv.sum()<20:
        print('WARNING: few large flows; treat conclusions as exploratory.')
    scaler = MinMaxScaler().fit(x)
    x,xv = scaler.transform(x),scaler.transform(xv)
    rf = RandomForestClassifier(n_estimators=a.trees,max_depth=20,min_samples_split=20,
        min_samples_leaf=6,random_state=a.seed,n_jobs=1).fit(x,b)
    hist=[]
    nets = [fit_net(x[b==j],y[b==j],xv[bv==j],yv[bv==j],a,j,hist) for j in (0,1)]
    global_nets = [fit_net(x,y,xv,yv,a,name,hist,w) for name,w in [('M1',False),('M2',True)]]
    save(out/'history.csv',hist)
    return dict(tau=tau,scaler=scaler,rf=rf,nets=nets,global_nets=global_nets)


def outputs(m, group):
    x,y=group
    s=x[:,-1]
    z=m['scaler'].transform(x)
    lo,hi=[predict(net,z) for net in m['nets']]
    prob=m['rf'].predict_proba(z)[:,1]
    t=m['tau']
    pred={'M0_CM':s,'M1_MSE':predict(m['global_nets'][0],z),
          'M2_weighted':predict(m['global_nets'][1],z),
          'M3_threshold':np.where(s>=t,hi,lo),'M4_PSML':np.where(prob>.5,hi,lo),
          'Oracle_only':np.where(y>=t,hi,lo)}
    return y,s,lo,hi,prob,pred


def evaluate(y,pred,t,out):
    rows=[]
    for name,v in pred.items():
        for group,mask in [('all',y>0),('small',y<t),('large',y>=t),
                           ('near',(y>=t/2)&(y<=2*t))]:
            if not mask.any():
                continue
            e=np.abs(v[mask]-y[mask])
            rows.append(dict(model=name,group=group,n=len(e),AAE=e.mean(),
                             ARE=(e/y[mask]).mean(),RMSE=np.sqrt((e**2).mean())))
            if group=='all':
                print(name, 'AAE',round(e.mean(),5))
    save(out/'metrics.csv',rows)


def main():
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--data',type=Path)
    g.add_argument('--demo',action='store_true')
    p.add_argument('--out',type=Path)
    for k,v in dict(window=1000000,limit=10000000,kib=128,tau=0,seed=42,epochs=60,trees=100).items():
        p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--inspect',action='store_true')
    a=p.parse_args()
    if a.demo:
        a.window,a.kib,a.epochs,a.trees=12000,2,6,12
    if not (0<a.window<2**32 and min(a.kib,a.trees,a.epochs)>0 and min(a.tau,a.limit,a.seed)>=0):
        p.error('Invalid size, epochs, threshold or seed')
    out=a.out or Path('results')/('synthetic' if a.demo else a.data.stem)
    out.mkdir(parents=True,exist_ok=True)
    (out/'config.json').write_text(json.dumps(vars(a),default=str,indent=2))
    sets=prepare(a,out)
    if a.inspect:
        return
    m=train(sets,a,out)
    joblib.dump(m,out/'model.joblib')
    val=outputs(m,sets['val'])
    test=outputs(m,sets['test'])
    y,s,lo,hi,prob,pred=test
    pr,rc,f1,_=precision_recall_fscore_support(y>=m['tau'],prob>.5,average='binary',zero_division=0)
    save(out/'classifier.csv',[dict(tau=m['tau'],precision=pr,recall=rc,F1=f1,
                                     large_test=int((y>=m['tau']).sum()))])
    from routing import optimize
    grid,summary=optimize(val,test)
    save(out/"validation_grid.csv",grid)
    save(out/"routing.csv",summary)
    evaluate(y,pred,m['tau'],out)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
