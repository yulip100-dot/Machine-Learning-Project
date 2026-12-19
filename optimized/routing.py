"""Inference-only ablations. Selection uses validation labels exclusively."""
import numpy as np


def mix(lo,hi,p,gamma):
    mask=np.maximum(p,1-p)<gamma
    hard=np.where(p>.5,hi,lo)
    return np.where(mask,(1-p)*lo+p*hi,hard), mask


def select(validation):
    y,s,lo,hi,p,_=validation
    rows=[]
    for gamma in (.5,.55,.60,.70,.80,.90,.95,1.0):
        v,mask=mix(lo,hi,p,gamma)
        rows.append(dict(gamma=gamma,blend_fraction=mask.mean(),
                         val_AAE=np.abs(v-y).mean(),
                         bounded_val_AAE=np.abs(np.clip(v,1,s)-y).mean()))
    best=min(rows,key=lambda r:(r['bounded_val_AAE'],r['blend_fraction'],r['gamma']))
    return best['gamma'],rows


def optimize(validation,test):
    gamma,rows=select(validation)
    y,s,lo,hi,p,pred=test
    v,mask=mix(lo,hi,p,gamma)
    pred['M5_soft']=(1-p)*lo+p*hi
    pred['M6_adaptive']=v
    pred['M7_bound_only']=np.clip(pred['M4_PSML'],1,s)
    pred['M8_adaptive_bound']=np.clip(v,1,s)
    return rows,[dict(gamma=gamma,test_blended=int(mask.sum()),test_n=len(y),
                      hard_outside=int(((pred['M4_PSML']<1)|(pred['M4_PSML']>s)).sum()))]
