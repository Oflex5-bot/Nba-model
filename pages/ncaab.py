"""Shared deterministic, pregame-only score model and market math."""
from collections import defaultdict, deque
import re
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from difflib import get_close_matches

SPORTS = {'ncaab': 'basketball_ncaab'}
COLS=['date','home_team','away_team','home_score','away_score','home_point_spread','over_under','home_money_line','away_money_line','home_point_spread_line','away_point_spread_line','over_line','under_line']
def implied(o):
    o=float(o)
    if not np.isfinite(o) or abs(o)<100: raise ValueError('Invalid American odds')
    return 100/(o+100) if o>0 else -o/(100-o)
def american(p):
    if not 0<p<1: return 'N/A'
    return f'{round(100*(1-p)/p) if p<=.5 else round(-100*p/(1-p)):+d}'
def odds_text(o): return f'{float(o):+g}' if o is not None else 'N/A'
def grade(ev):
    if not np.isfinite(ev): return 'N/A'
    return next(g for t,g in [(10,'A+'),(8,'A'),(6,'A-'),(5,'B+'),(4,'B'),(3,'B-'),(2,'C+'),(1,'C'),(0.000000001,'C-'),(-2,'D'),(-5,'E'),(-float('inf'),'F')] if ev>=t)

def probability_metrics(p,y):
    p,y=np.asarray(p,float),np.asarray(y,float)
    bins=np.minimum((p*10).astype(int),9)
    ece=sum(np.mean(bins==i)*abs(p[bins==i].mean()-y[bins==i].mean()) for i in range(10) if np.any(bins==i))
    return {'test decisions':len(y),'ECE':float(ece),'baseline Brier':0.25,'Brier (no push)':float(np.mean((p-y)**2))}

def quality_grade(row, metrics):
    ev=row.get('EV %')
    if not finite_number(ev): return 'N/A','Unavailable'
    g=grade(ev)
    if ev<=0:return g,'Nonpositive EV'
    gap=row.get('Family gap (pp)')
    if not finite_number(gap) or gap>10 or ev>=30:return min_grade(g,'C-'),'Missing benchmark, disagreement or extreme EV'
    evidence=metrics.get('grade evidence',{}).get(g,{})
    if not metrics.get('probability validation passed',False):return min_grade(g,'C-'),'Held-out probability validation not passed'
    if not evidence.get('passed',False):return min_grade(g,'C-'),'Grade-specific held-out return evidence insufficient'
    return min_grade(g,'C+'),'Single holdout evidence only; prospective validation required'

def min_grade(a,b):
    order=['A+','A','A-','B+','B','B-','C+','C','C-','D','E','F']
    return order[max(order.index(a),order.index(b))]

def provisional_grade(ev, disagreement, count):
    g=grade(ev)
    if ev<=0:return g
    if count<4 or disagreement>5 or ev>=30:return min_grade(g,'C-')
    return min_grade(g,'C+')

def market_math(prices, probs=None):
    raw=np.array([implied(o) for o in prices]); nv=raw/raw.sum(); rows=[]
    for i,o in enumerate(prices):
        r={'Odds':odds_text(o),'Implied %':100*raw[i],'No-vig %':100*nv[i],'No-vig odds':american(nv[i]),'Vig %':100*(raw.sum()-1),'Hold %':100*(1-1/raw.sum()),'Status':'SKIP'}
        if probs is not None:
            w,l,p=probs[i]; q=w/(w+l) if w+l else np.nan; ev=100*(w*(1/raw[i]-1)-l)
            r.update({'Model win %':100*w,'Model % (no push)':100*q,'Push %':100*p,'Model odds':american(q),'Edge (pp)':100*(q-nv[i]),'EV %':ev,'Grade':grade(ev)})
        else: r.update({k:'N/A' for k in ['Model win %','Model % (no push)','Push %','Model odds','Edge (pp)','EV %','Grade']})
        rows.append(r)
    return rows

def select_play(rows, validated=False):
    for r in rows: r["Status"]="SKIP"
    eligible=[r for r in rows if isinstance(r.get("EV %"),(float,int)) and r["EV %"]>=1 and r["Edge (pp)"]>0]
    if validated and eligible: max(eligible,key=lambda r:r["EV %"])["Status"]="PLAY"
    return rows

def norm(s): return re.sub(r'[^a-z0-9]+',' ',str(s).lower()).strip()
def features(hist,h,a,date):
    out=[]
    for t in (h,a):
        games=hist.get(t,[])
        if len(games)<5:return None
        for n in WINDOWS:
            v=np.array([(x[1],x[2]) for x in list(games)[-n:]])
            out.extend([v[:,0].mean(),v[:,1].mean(),(v[:,0]>v[:,1]).mean()])
        out.append(min(180,(date-games[-1][0]).days))
        # Historical-only derived features; never use the current game's result.
        v=np.asarray([(g[1],g[2]) for g in games],dtype=float)
        margin=v[:,0]-v[:,1]; total=v.sum(axis=1)
        out.extend([margin.std(),total.std(),v[:,0].std(),v[:,1].std(),
                    margin[-5:].mean()-margin.mean(),total[-5:].mean()-total.mean(),
                    np.mean(margin>0),np.mean(margin==0),
                    sum((date-g[0]).days<=7 for g in games),
                    sum((date-g[0]).days<=14 for g in games)])
    return out


ADVANCED = {'ncaab': [('ncaab_advanced_stats.csv', 'School', ['SRS', 'SOS', 'W-L%', 'FG%', '3P%', 'FT%', 'ORB', 'TRB', 'AST', 'STL', 'BLK', 'TOV', 'G'])]}
def advanced_name(s):
    return norm(re.sub(r'\s+NCAA\s*$','',str(s).replace('*',''),flags=re.I))

def read_advanced(sport,root):
    tables=[]
    for filename,team,cols in ADVANCED[sport]:
        d=pd.read_csv(root/filename)
        missing=set([team]+cols)-set(d.columns)
        if missing: raise ValueError(f'{filename}: missing {sorted(missing)}')
        d=d.dropna(subset=[team]).copy(); d['_team']=d[team].map(advanced_name)
        d=d[~d['_team'].duplicated(keep=False)]
        tables.append((d.set_index('_team')[cols].apply(pd.to_numeric,errors='coerce'),cols))
    return tables

def advanced_features(tables,h,a):
    result=[]
    for team in (h,a):
        name=advanced_name(team)
        for table,cols in tables:
            matches=[k for k in table.index if k==name or name.startswith(k+' ') or k.startswith(name+' ')]
            key=name if name in table.index else matches[0] if len(matches)==1 else None
            result.extend(table.loc[key].tolist() if key is not None else [np.nan]*len(cols))
    return result


def read_dated_advanced(sport, root):
    tables=[]
    for filename,team,cols in ADVANCED[sport]:
        path=root/filename.replace('.csv','_history.csv')
        if not path.exists(): continue
        d=pd.read_csv(path)
        missing=set([team,'available_at']+cols)-set(d.columns)
        if missing: raise ValueError(f'{path.name}: missing {sorted(missing)}')
        d['_date']=pd.to_datetime(d['available_at'],errors='raise',utc=True).dt.tz_convert(None)
        if d['_date'].isna().any(): raise ValueError(f'{path.name}: missing availability date')
        d['_team']=d[team].map(advanced_name)
        if d.duplicated(['_team','_date']).any(): raise ValueError(f'{path.name}: duplicate team/date')
        groups={k:(g['_date'].to_numpy(),g[cols].apply(pd.to_numeric,errors='coerce').to_numpy()) for k,g in d.sort_values('_date').groupby('_team')}
        tables.append((groups,cols))
    return tables

def dated_features(tables,h,a,date):
    result=[]
    # Historical game data has day precision: exclude all same-day snapshots.
    cutoff=np.datetime64(pd.Timestamp(date).normalize().tz_localize(None))
    for team in (h,a):
        name=advanced_name(team)
        for groups,cols in tables:
            key=name if name in groups else None
            if key is None:
                matches=[k for k in groups if name.startswith(k+' ') or k.startswith(name+' ')]
                key=matches[0] if len(matches)==1 else None
            if key is None: result.extend([np.nan]*len(cols)); continue
            dates,values=groups[key]; i=dates.searchsorted(cutoff,side='left')-1
            result.extend(values[i].tolist() if i>=0 and cutoff-dates[i]<=np.timedelta64(365,'D') else [np.nan]*len(cols))
    return result

def quote_features(prices, spread, total):
    try:
        raw=np.array([implied(v) for v in prices]); s=float(spread); t=float(total)
        if not np.isfinite([s,t]).all() or t<=0 or not 1.0 <= raw.sum() <= 1.25:return None
        return [raw[0]/raw.sum(),s,t]
    except (ValueError,TypeError):return None

def historical_quote(r):
    return quote_features([r.home_money_line,r.away_money_line],r.home_point_spread,r.over_under)

def book_quote(book,h,a):
    def pair(k,names):
        m=next(m for m in book['markets'] if m['key']==k)
        if len(m['outcomes'])!=2: raise ValueError('Not two-way')
        return [next(o for o in m['outcomes'] if o['name']==n) for n in names]
    q=[np.nan]*3
    try:
        ml=pair('h2h',[h,a]); raw=[implied(o['price']) for o in ml]; q[0]=raw[0]/sum(raw)
    except (StopIteration,KeyError,TypeError,ValueError):pass
    try:
        sp=pair('spreads',[h,a]); p=float(sp[0]['point'])
        if np.isfinite(p) and p==-float(sp[1]['point']):q[1]=p
    except (StopIteration,KeyError,TypeError,ValueError):pass
    try:
        to=pair('totals',['Over','Under']); p=float(to[0]['point'])
        if np.isfinite(p) and p>0 and p==float(to[1]['point']):q[2]=p
    except (StopIteration,KeyError,TypeError,ValueError):pass
    # Market/Hybrid remain unavailable without complete inputs until partial-input models are validated.
    return q if np.isfinite(q).all() else None

def score_draws(mu,res,sport):
    draws=res+mu
    hs=np.maximum(0,np.rint((draws[:,1]+draws[:,0])/2)); aw=np.maximum(0,np.rint((draws[:,1]-draws[:,0])/2))
    if sport!='nfl':
        tie=hs==aw; hs[tie & (draws[:,0]>=0)]+=1; aw[tie & (draws[:,0]<0)]+=1
    return hs-aw,hs+aw,mu


from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

def sanitize_features(X):
    X = np.asarray(X, dtype=float).copy()
    X[~np.isfinite(X)] = np.nan
    return X

class ScoreEnsemble:
    def __init__(self, models, weights, feature_mask):
        self.models, self.weights = models, np.asarray(weights)
        self.feature_mask = np.asarray(feature_mask, dtype=bool)
    def predict(self, X):
        return np.column_stack([m.predict(sanitize_features(X)[:, self.feature_mask]) for m in self.models]) @ self.weights

def variable_features(X):
    X = np.asarray(X, dtype=float)
    return np.array([np.unique(c[np.isfinite(c)]).size > 1 for c in X.T], dtype=bool)

# Persist each completed learner separately; cache keys include training arrays and settings.
from joblib import Memory
from threadpoolctl import threadpool_limits

def _fit_checkpoint(model, X, y):
    with threadpool_limits(limits=2):
        return model.fit(X, y)

def checkpoint_fit(model, X, y, sport):
    import os
    from pathlib import Path
    root = Path(os.environ.get('SPORT_MODEL_CACHE', str(Path(__file__).resolve().parent.parent / '.training_cache')))
    cache = Memory(root / sport / 'learner_v1', verbose=0)
    return cache.cache(_fit_checkpoint)(model, X, y)

def fit_score_ensemble(X, y, dates, sport):
    # Tune only within the training period; calibration and test stay untouched.
    unique = np.unique(dates)
    cutoff = unique[int(len(unique)*.8)]
    early, late = dates < cutoff, dates >= cutoff
    depth = {'nba':3,'ncaab':4,'nfl':2,'ncaaf':3,'nhl':2}[sport]
    def candidates():
        return [XGBRegressor(n_estimators=120,max_depth=depth,learning_rate=.05,reg_lambda=5,n_jobs=2,random_state=42),
                XGBRegressor(n_estimators=200,max_depth=depth+1,learning_rate=.035,reg_lambda=10,n_jobs=2,random_state=42),
                HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,l2_regularization=5,early_stopping=False,random_state=42),
                make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True,add_indicator=True),StandardScaler(),Ridge(alpha=20))]
    X = sanitize_features(X)
    full_mask = variable_features(X)
    if not full_mask.any():
        raise ValueError("No variable training features")
    early_mask = variable_features(X[early])
    models=candidates()
    if early.sum()<30 or late.sum()<10 or not early_mask.any():
        return ScoreEnsemble([checkpoint_fit(models[0],X[:,full_mask],y,sport)],[1.],full_mask)
    models=[checkpoint_fit(m,X[early][:,early_mask],y[early],sport) for m in models]
    P=np.column_stack([m.predict(X[late][:,early_mask]) for m in models])
    # Compare single learners and convex blends; choose by validation MAE.
    weights=np.array([[a,b,c,4-a-b-c] for a in range(5) for b in range(5-a) for c in range(5-a-b)],dtype=float)/4
    best=weights[np.argmin(np.abs(P@weights.T-y[late,None]).mean(axis=0))]
    active=np.flatnonzero(best>0); fresh=candidates()
    return ScoreEnsemble([checkpoint_fit(fresh[i],X[:,full_mask],y,sport) for i in active],best[active],full_mask)

from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression

def calibration_input(p, method):
    p=np.clip(np.asarray(p),1e-6,1-1e-6)
    if method=='linear_probability': return p.reshape(-1,1)
    if method=='beta': return np.column_stack([np.log(p),-np.log1p(-p)])
    return np.log(p/(1-p)).reshape(-1,1)

def apply_calibrator(p, spec):
    method,model=spec
    if method=='raw': return np.asarray(p)
    if method=='shrink': return .5+model*(np.asarray(p)-.5)
    if method=='isotonic': return model.predict(np.asarray(p))
    return model.predict_proba(calibration_input(p,method))[:,1]

def paired_market_probability(odds):
    try:
        a,b=[implied(o) for o in odds]
        if not 1.0 <= a+b <= 1.25: return np.nan
        return a/(a+b)
    except (ValueError,TypeError): return np.nan

def fit_calibrator(samples):
    # Chronological model selection; final test is never used here.
    if len(samples)<100:return ('raw',None)
    p,y=np.asarray(samples).T; split=int(len(p)*.7)
    if len(np.unique(y[:split]))<2 or len(np.unique(y[split:]))<2:return ('raw',None)
    def fit(method,p,y):
        if method=='raw':return (method,None)
        if method=='shrink':
            x=p-.5; return (method,float(np.clip(np.dot(x,y-.5)/(np.dot(x,x)+10),0,1)))
        if method=='isotonic':return (method,IsotonicRegression(out_of_bounds='clip',y_min=.005,y_max=.995).fit(p,y))
        return (method,LogisticRegression(C=.1).fit(calibration_input(p,method),y))
    methods=['raw','shrink','platt','beta','linear_probability'] + (['isotonic'] if split>=1000 else [])
    def loss(m):
        losses=[]
        for lo,hi in [(int(len(p)*.5),int(len(p)*.7)),(int(len(p)*.7),int(len(p)*.85)),(int(len(p)*.85),len(p))]:
            if len(np.unique(y[:lo]))<2 or hi<=lo: continue
            q=np.clip(apply_calibrator(p[lo:hi],fit(m,p[:lo],y[:lo])),.005,.995)
            losses.extend((-y[lo:hi]*np.log(q)-(1-y[lo:hi])*np.log1p(-q)).tolist())
        return float(np.mean(losses)) if losses else float('inf')
    best=min(methods,key=lambda m:loss(m)+(0 if m=='raw' else .002))
    return fit(best,p,y)

def fit_market_weight(samples, spec):
    # Learn only from calibration-period observations, not final test outcomes.
    if len(samples)<200:return 0.0
    p,b,y=np.asarray(samples,float).T
    # Refit calibration on early observations for honest weight selection.
    cut=int(len(p)*.6)
    early=fit_calibrator(list(zip(p[:cut],y[:cut])))
    q=np.clip(apply_calibrator(p[cut:],early),.005,.995); b=b[cut:]; y=y[cut:]
    def loss(w):
        z=np.clip(w*q+(1-w)*b,1e-6,1-1e-6)
        return -np.mean(y*np.log(z)+(1-y)*np.log1p(-z))
    # Prefer the market baseline unless the learned adjustment improves log loss.
    w=float(min(np.linspace(0,1,21),key=lambda w:loss(w)+.002*w*w))
    # Require improvement on chronological validation, not merely a nonzero weight.
    return w if loss(0)-loss(w)>.002 else 0.0

def market_cases(y,r):
    return [('h2h',0,y[0],[r.home_money_line,r.away_money_line]),('spreads',r.home_point_spread,y[0]+r.home_point_spread,[r.home_point_spread_line,r.away_point_spread_line]),('totals',r.over_under,y[1]-r.over_under,[r.over_line,r.under_line])]


# Direct conditional outcome models, fitted only on the chronological fit partition.
def direct_input(z, key, point):
    return np.r_[np.asarray(z,dtype=float), float(point)]

def direct_models(Z,Y,records,fit,cal,models,res,sport):
    result={}
    for key in ('h2h','spreads','totals'):
        xx=[]; yy=[]
        for z,y,r in zip(Z[fit],Y[fit],[r for r,v in zip(records,fit) if v]):
            _,point,outcome,_=next(c for c in market_cases(y,r) if c[0]==key)
            if np.isfinite([point,outcome]).all() and outcome!=0:
                xx.append(direct_input(z,key,point)); yy.append(int(outcome>0))
        if len(yy)<200 or len(set(yy))<2: continue
        model=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True,add_indicator=True),StandardScaler(),LogisticRegression(C=.05,max_iter=1000))
        model=checkpoint_fit(model,sanitize_features(xx),np.asarray(yy),sport)
        raw=[]; direct=[]; actual=[]
        for z,y,r in zip(Z[cal],Y[cal],[r for r,v in zip(records,cal) if v]):
            _,point,outcome,_=next(c for c in market_cases(y,r) if c[0]==key)
            if not np.isfinite([point,outcome]).all() or outcome==0: continue
            draws=score_draws(np.array([m.predict(z[None,:])[0] for m in models]),res,sport)
            w,l,_=probabilities(draws,key,point)[0]
            if w+l==0: continue
            raw.append(w/(w+l)); direct.append(direct_probability(model,z,key,point)); actual.append(int(outcome>0))
        if len(actual)<100: continue
        a,b,y=map(np.asarray,(raw,direct,actual))
        def loss(weight):
            q=np.clip((1-weight)*a+weight*b,1e-6,1-1e-6)
            return float(np.mean(-y*np.log(q)-(1-y)*np.log1p(-q)))
        weight=min((0.,.25,.5,.75,1.),key=loss)
        if loss(0)-loss(weight)>.001: result[key]=(model,weight)
    return result

def direct_probability(model,z,key,point):
    return float(model.predict_proba(sanitize_features([direct_input(z,key,point)]))[0,1])

def direct_blend(draws, z, direct, key, point):
    w,l,p=probabilities(draws,key,point)[0]
    if key in direct and w+l>0:
        model,weight=direct[key]; q=(1-weight)*w/(w+l)+weight*direct_probability(model,z,key,point)
        w,l=(1-p)*q,(1-p)*(1-q)
    return w,l,p

def fit_engines(X,Y,records,sport):
    quotes=[historical_quote(r) for r in records]; valid=np.array([q is not None for q in quotes]); Q=np.array([q if q is not None else [np.nan]*3 for q in quotes]); dates=np.array([r.date for r in records]); unique=np.unique(dates); c1=unique[int(len(unique)*.60)]; cr=unique[int(len(unique)*.75)]; c2=unique[int(len(unique)*.85)]
    base_masks=(dates<c1,(dates>=c1)&(dates<cr),(dates>=cr)&(dates<c2),dates>=c2)
    engines={}; report={}
    for name,Z in [('Independent',X),('Market',Q),('Hybrid',np.column_stack([X,Q]))]:
        fit,cal,pc,test=[m if name=='Independent' else m&valid for m in base_masks]
        if min(fit.sum(),cal.sum(),pc.sum(),test.sum())<30:continue
        models=[fit_score_ensemble(Z[fit],Y[fit,j],dates[fit],sport) for j in range(2)]
        pred=lambda z:np.column_stack([m.predict(z) for m in models]); res=Y[cal]-pred(Z[cal]); tp=pred(Z[test]); actual=Y[test]; rr=np.array(records,dtype=object) if False else [r for r,v in zip(records,test) if v]
        direct=direct_models(Z,Y,records,fit,cal,models,res,sport)
        cal_samples={k:[] for k in ('h2h','spreads','totals')}; anchor_samples={k:[] for k in cal_samples}
        for mu,y,r,z in zip(pred(Z[pc]),Y[pc],[r for r,v in zip(records,pc) if v],Z[pc]):
            draws=score_draws(mu,res,sport)
            for k,point,outcome,odds in market_cases(y,r):
                if not np.isfinite([point,outcome]).all() or outcome==0:continue
                w,l,p=direct_blend(draws,z,direct,k,point)
                if w+l>0:
                    cal_samples[k].append((w/(w+l),float(outcome>0)))
                    b=paired_market_probability(odds)
                    if np.isfinite(b):anchor_samples[k].append((w/(w+l),b,float(outcome>0)))
        calibrators={k:fit_calibrator(v) for k,v in cal_samples.items()}
        if name!='Independent':calibrators['_market_weights']={k:fit_market_weight(anchor_samples[k],calibrators[k]) for k in cal_samples}
        calibrators['_direct']=direct
        engines[name]=(models,res,calibrators); stats={'training':int(fit.sum()),'calibration':int(cal.sum()),'test':int(test.sum()),'margin MAE':float(np.abs(tp[:,0]-actual[:,0]).mean()),'total MAE':float(np.abs(tp[:,1]-actual[:,1]).mean())}
        stats['probability calibration']={k:v[0] for k,v in calibrators.items() if not k.startswith('_')}; stats['direct probability weights']={k:v[1] for k,v in direct.items()}; stats['learned model weights']=calibrators.get('_market_weights',{}); stats['probability calibration games']=int(pc.sum()); samples={k:[] for k in ['h2h','spreads','totals']}; returns={k:[] for k in samples}; raw_samples={k:[] for k in samples}; paired={k:[] for k in samples}; audit={k:[] for k in samples}; thresholds={k:{t:[] for t in (1,3,5,10)} for k in samples}
        for mu,y,r,z in zip(tp,actual,rr,Z[test]):
            draws=score_draws(mu,res,sport)
            for k,point,outcome,odds in [('h2h',0,y[0],[r.home_money_line,r.away_money_line]),('spreads',r.home_point_spread,y[0]+r.home_point_spread,[r.home_point_spread_line,r.away_point_spread_line]),('totals',r.over_under,y[1]-r.over_under,[r.over_line,r.under_line])]:
                if not np.isfinite([point,outcome]).all():continue
                raw=probabilities(draws,k,point); rw,rl,_=raw[0]
                if outcome!=0 and rw+rl>0:raw_samples[k].append((rw/(rw+rl),float(outcome>0)))
                probs=probabilities((*draws,calibrators,z),k,point,odds); w,l,p=probs[0]
                if outcome!=0 and w+l>0:samples[k].append((w/(w+l),float(outcome>0)))
                try:
                    if not np.isfinite(paired_market_probability(odds)): continue
                    ev=[v[0]/implied(o)-v[0]-v[1] for v,o in zip(probs,odds)]; i=int(np.argmax(ev))
                    if outcome!=0 and w+l>0:
                        ip=np.array([implied(o) for o in odds]); paired[k].append((w/(w+l),ip[0]/ip.sum(),float(outcome>0)))
                    result=0 if outcome==0 else 1/implied(odds[i])-1 if (outcome>0)==(i==0) else -1
                    if ev[i]>=.01:
                        returns[k].append(result)
                        audit[k].append((str(r.date)[:4],float(ev[i]),float(result)))
                    for t,values in thresholds[k].items():
                        if ev[i]>=t/100:values.append(result)
                except (ValueError,TypeError):pass
        for k,vals in samples.items():
            if vals:
                p,y=np.array(vals).T; p=np.clip(p,1e-6,1-1e-6); stats[k]={'Brier (no push)':float(np.mean((p-y)**2)),'log loss (no push)':float(-np.mean(y*np.log(p)+(1-y)*np.log(1-p))),'accuracy (no push)':float(np.mean((p>=.5)==y)),'experimental bets':len(returns[k]),'experimental ROI %':float(100*np.mean(returns[k])) if returns[k] else None}
        for k in samples:
            if raw_samples[k]:
                rp,ry=np.array(raw_samples[k]).T; stats[k]['raw Brier']=float(np.mean((rp-ry)**2))
                stats[k].update(probability_metrics(*np.array(samples[k]).T))
                if paired[k]:
                    mp,bp,yy=np.array(paired[k]).T; stats[k]['matched market Brier']=float(np.mean((bp-yy)**2)); stats[k]['matched model Brier']=float(np.mean((mp-yy)**2))
                    stats[k]['probability validation passed']=bool(len(yy)>=200 and stats[k]['ECE']<=.05 and stats[k]['matched model Brier']<stats[k]['matched market Brier'])
                if audit[k]:
                    af=pd.DataFrame(audit[k],columns=['year','expected','realized']); v=af.realized.to_numpy(); stats[k]['profit units']=float(v.sum()); stats[k]['mean projected EV %']=float(100*af.expected.mean()); stats[k]['ROI by calendar year']={str(year):{'bets':int(len(g)),'ROI %':float(100*g.realized.mean())} for year,g in af.groupby('year')}; stats[k]['profitability screen passed']=False # single holdout cannot establish persistent profitability
                    stats[k]['EV-only grade audit']={str(g):{'bets':int(len(a)),'ROI %':float(100*a.realized.mean())} for g,a in af.groupby(af.expected.map(lambda e:grade(100*e)))}
                    stats[k]['grade evidence']={}
                    for label, group in af.groupby(af.expected.map(lambda e:grade(100*e))):
                        annual=group.groupby('year').realized.agg(['size','mean'])
                        n=len(group); roi=float(group.realized.mean())
                        stats[k]['grade evidence'][label]={'bets':n,'ROI %':100*roi,'years':len(annual),'passed':bool(n>=200 and len(annual)>=3 and (annual['size']>=30).all() and (annual['mean']>0).all())}
                stats[k]['fixed threshold sensitivity (not tuned on test)']={str(t):{'bets':len(v),'ROI %':float(100*np.mean(v)) if v else None,'max drawdown units':float(np.max(np.maximum.accumulate(np.r_[0,np.cumsum(v)])-np.r_[0,np.cumsum(v)])) if v else None} for t,v in thresholds[k].items()}
        stats['margin ensemble'] = [(type(m).__name__,float(w)) for m,w in zip(models[0].models,models[0].weights)]; stats['total ensemble'] = [(type(m).__name__,float(w)) for m,w in zip(models[1].models,models[1].weights)]; report[name]=stats
    return engines,report

def engine_predictions(bundle,engines,h,a,date,sport,quote):
    if date<=bundle[4]:return {}
    hist=bundle[2]; hh=resolve(h,hist); aa=resolve(a,hist); x=None
    if hh and aa and hh!=aa and all((date-hist[t][-1][0]).days<=300 for t in (hh,aa)):
        x=features(hist,hh,aa,date)
        if x is not None and bundle[5]:x=x+dated_features(bundle[5],hh,aa,date)
    out={}
    for name,(models,res,calibrators) in engines.items():
        z=quote if name=='Market' else (x+quote if name=='Hybrid' and x is not None and quote is not None else x if name=='Independent' else None)
        if z is not None:out[name]=(*score_draws(np.array([m.predict(np.array([z]))[0] for m in models]),res,sport),calibrators,z)
    return out

def train(path, sport=None, snapshot_date=None):
    tables=read_dated_advanced(sport,Path(path).parent)
    cutoff=pd.Timestamp(snapshot_date) if snapshot_date else None
    d=pd.read_csv(path,usecols=COLS);
    canonical={}
    for team in sorted(set(d.home_team.dropna()) | set(d.away_team.dropna())):
        canonical.setdefault(norm(team),team)
    for col in ('home_team','away_team'):
        d[col]=d[col].map(lambda team: canonical.get(norm(team),team) if pd.notna(team) else team)
    d['date']=pd.to_datetime(d.date,errors='coerce'); d=d.dropna(subset=['date','home_team','away_team','home_score','away_score']).sort_values('date'); d=d[(d.home_score>=0)&(d.away_score>=0)].drop_duplicates(['date','home_team','away_team'])
    if cutoff is not None:
        d=d[d.date < cutoff]
    hist=defaultdict(lambda:deque(maxlen=max(WINDOWS))); X=[]; Y=[]; records=[]
    for date,group in d.groupby('date',sort=True):
        for r in group.itertuples(index=False):
            x=features(hist,r.home_team,r.away_team,date)
            if x is not None:
                if tables:
                    extra=dated_features(tables,r.home_team,r.away_team,date)
                    x=x+extra
                X.append(x); Y.append([r.home_score-r.away_score,r.home_score+r.away_score]); records.append(r)
        for r in group.itertuples(index=False):
            hist[r.home_team].append((date,r.home_score,r.away_score)); hist[r.away_team].append((date,r.away_score,r.home_score))
    if len(X)<300: raise ValueError("Insufficient games after verified advanced-stat snapshot; need at least 300 eligible games.")
    X=np.array(X); Y=np.array(Y); dates=np.array([r.date for r in records]); unique=np.unique(dates); c1=unique[int(len(unique)*.70)]; c2=unique[int(len(unique)*.85)]; fit=dates<c1; cal=(dates>=c1)&(dates<c2); test=dates>=c2
    engines,report=fit_engines(X,Y,records,sport)
    if 'Independent' not in engines: raise ValueError('Insufficient chronological training data')
    models,residual,calibrators=engines['Independent']; metrics=report['Independent']
    return (models,residual,dict(hist),metrics,d.date.max(),tables),engines,report

TEAM_ALIASES = {'unc greensboro': ('nc_greensboro',), 'uncg': ('nc_greensboro',), 'north carolina greensboro': ('nc_greensboro',), 'unc asheville': ('nc_asheville',), 'unca': ('nc_asheville',), 'north carolina asheville': ('nc_asheville',), 'unc wilmington': ('nc_wilmington',), 'uncw': ('nc_wilmington',), 'north carolina wilmington': ('nc_wilmington',), 'utsa': ('tex_san_antonio',), 'texas san antonio': ('tex_san_antonio',), 'ut san antonio': ('tex_san_antonio',), 'uconn': ('connecticut',), 'fau': ('florida_atlantic',), 'fiu': ('florida_intl',), 'florida international': ('florida_intl',), 'ucf': ('central_florida',), 'usf': ('south_florida',), 'app state': ('appalachian_st',), 'appalachian state': ('appalachian_st',), 'nc state': ('north_carolina_state',), 'ole miss': ('mississippi',), 'umass': ('massachusetts',), 'miami fl': ('miami_florida',), 'miami hurricanes': ('miami_florida',), 'miami oh': ('miami_ohio',), 'miami redhawks': ('miami_ohio',), 'louisiana state': ('lsu',), 'southern methodist': ('smu',), 'texas christian': ('tcu',), 'southern california': ('usc',), 'usc trojans': ('usc',), 'alabama birmingham': ('uab',), 'texas el paso': ('utep',), 'nevada las vegas': ('unlv',), 'brigham young': ('byu',), 'american': ('american_u',), 'boston university': ('boston',), 'charlotte': ('charlotte_u',), 'unc charlotte': ('charlotte_u',), 'charleston southern': ('charl_southern',), 'central arkansas': ('cent_arkansas',), 'little rock': ('arkansas_lr',), 'arkansas little rock': ('arkansas_lr',), 'arkansas pine bluff': ('ark_pine_bluff',), 'uapb': ('ark_pine_bluff',), 'coastal carolina': ('coast_carolina',), 'central connecticut': ('central_connecticut_state',), 'ccsu': ('central_connecticut_state',), 'uc irvine': ('cal_irvine',), 'uc riverside': ('cal_riverside',), 'uc santa barbara': ('cal_santa_barbara',), 'ucsb': ('cal_santa_barbara',), 'cal poly': ('cal_poly_slo',), 'cal poly slo': ('cal_poly_slo',), 'cal poly s l o': ('cal_poly_slo',), 'cal state fullerton': ('cs_fullerton',), 'csu fullerton': ('cs_fullerton',), 'cal state northridge': ('cs_northridge',), 'csun': ('cs_northridge',), 'cal state bakersfield': ('csu_bakersfield',), 'cal': ('california',), 'california golden bears': ('california',), 'cal baptist': ('california_baptist',), 'fairleigh dickinson': ('fair_dickinson',), 'fdu': ('fair_dickinson',), 'uic': ('illinois_chicago',), 'purdue fort wayne': ('ipfw',), 'fort wayne': ('ipfw',), 'iupui': ('iu_indy',), 'iu indianapolis': ('iu_indy',), 'liu': ('long_island',), 'liu brooklyn': ('long_island',), 'loyola maryland': ('loyola_md',), 'loyola md': ('loyola_md',), 'maryland eastern shore': ('md_e_shore',), 'umes': ('md_e_shore',), 'middle tennessee': ('middle_tenn_st',), 'middle tennessee state': ('middle_tenn_st',), 'mtsu': ('middle_tenn_st',), 'mississippi valley state': ('miss_valley_st',), 'north carolina central': ('n_carolina_cent',), 'nc central': ('n_carolina_cent',), 'nccu': ('n_carolina_cent',), 'north carolina a t': ('n_carolina_at',), 'nc a t': ('n_carolina_at',), 'north carolina at': ('n_carolina_at',), 'north dakota state': ('n_dakota_state',), 'ndsu': ('n_dakota_state',), 'njit': ('n.j.i.t.',), 'new jersey institute of technology': ('n.j.i.t.',), 'omaha': ('nebraska_omaha',), 'nebraska omaha': ('nebraska_omaha',), 'northern arizona': ('north_arizona',), 'new mexico state': ('new_mexico_st',), 'nmsu': ('new_mexico_st',), 'northwestern state': ('northwestern_st',), 'penn': ('pennsylvania',), 'pitt': ('pittsburgh',), 'prairie view a m': ('prairie_view_am',), 'prairie view': ('prairie_view_am',), 'queens university': ('queens_nc',), 'queens university of charlotte': ('queens_nc',), 'queens nc': ('queens_nc',), 'south carolina state': ('s_carolina_st',), 'sc state': ('s_carolina_st',), 'saint marys': ('saint_marys_ca',), 'st marys': ('saint_marys_ca',), 'saint mary s': ('saint_marys_ca',), 'st mary s': ('saint_marys_ca',), 'st louis': ('saint_louis',), 'sam houston state': ('sam_houston',), 'southeastern louisiana': ('se_louisiana',), 'southeast missouri state': ('se_missouri_state',), 'semo': ('se_missouri_state',), 'stephen f austin': ('sf_austin',), 'sfa': ('sf_austin',), 'siue': ('siu_edwardsville',), 'southern illinois edwardsville': ('siu_edwardsville',), 'southern illinois': ('so_illinois',), 'siu': ('so_illinois',), 'southern indiana': ('southern_indiana',), 'usi': ('southern_indiana',), 'southern mississippi': ('southern_miss',), 'st johns': ("st._john's",), 'saint johns': ("st._john's",), 'st john s': ("st._john's",), 'st peters': ("st._peter's",), 'saint peters': ("st._peter's",), 'st peter s': ("st._peter's",), 'saint josephs': ("st_joseph's",), 'st josephs': ("st_joseph's",), 'saint joseph s': ("st_joseph's",), 'saint bonaventure': ('st_bonaventure',), 'st thomas': ('st_thomas___minn',), 'saint thomas': ('st_thomas___minn',), 'st thomas mn': ('st_thomas___minn',), 'st thomas minnesota': ('st_thomas___minn',), 'texas a m': ('texas_am',), 'texas a m commerce': ('texas_am_commerce',), 'east texas a m': ('east_texas_a&m',), 'texas am corpus christi': ('texas_a&m_corpus_christi',), 'texas a m corpus christi': ('texas_a&m_corpus_christi',), 'tamu cc': ('texas_a&m_corpus_christi',), 'ut martin': ('tenn_martin',), 'tennessee martin': ('tenn_martin',), 'east tennessee state': ('east_tenn_st',), 'etsu': ('east_tenn_st',), 'ut arlington': ('tx_arlington',), 'texas arlington': ('tx_arlington',), 'utrgv': ('ut_rio_grande',), 'ut rio grande valley': ('ut_rio_grande',), 'texas rio grande valley': ('ut_rio_grande',), 'louisiana': ('ul_lafayette',), 'louisiana lafayette': ('ul_lafayette',), 'louisiana monroe': ('ul_monroe',), 'ulm': ('ul_monroe',), 'kansas city': ('umkc',), 'missouri kansas city': ('umkc',), 'vcu': ('va_commonwealth',), 'virginia commonwealth': ('va_commonwealth',), 'green bay': ('wisc_green_bay',), 'wisconsin green bay': ('wisc_green_bay',), 'milwaukee': ('wisc_milwaukee',), 'wisconsin milwaukee': ('wisc_milwaukee',), 'houston christian': ('houston_christian',), 'houston baptist': ('houston_christian',), 'dixie state': ('utah_tech',), 'south carolina upstate': ('usc_upstate',), 'maryland baltimore county': ('umbc',), 'alabama a m': ('alabama_am',), 'florida a m': ('florida_am',), 'eastern washington': ('e_washington',), 'mcneese': ('mcneese_state',), 'nicholls': ('nicholls_state',), 'sacramento st': ('sacramento_state',), 'tarleton state': ('tarleton',), 'mount st marys': ("mount_st_mary's",), 'mount saint marys': ("mount_st_mary's",), 'mount st mary s': ("mount_st_mary's",), 'northern kentucky norse': ('northern_kentucky',), 'south carolina st bulldogs': ('s_carolina_st',), 'south carolina st': ('s_carolina_st',), 'detroit mercy': ('detroit',), 'uc san diego': ('uc_san_diego',), 'uc davis': ('uc_davis',), 'saint francis pa': ('st_francis_pa', 'st_francis_(pa)'), 'st francis pa': ('st_francis_pa', 'st_francis_(pa)'), 'se missouri st': ('se_missouri_state',), 'southeast missouri st': ('se_missouri_state',), 'mississippi valley st': ('miss_valley_st',), 'north carolina a and t': ('n_carolina_at',), 'texas a and m': ('texas_am',), 'iu indy': ('iu_indy',), 'northern kentucky': ('northern_kentucky',), 'nc greensboro': ('nc_greensboro',), 'app st': ('appalachian_st',), 'appalachian st': ('appalachian_st',), 'nc st': ('north_carolina_state',), 'louisiana st': ('lsu',), 'middle tennessee st': ('middle_tenn_st',), 'north dakota st': ('n_dakota_state',), 'new mexico st': ('new_mexico_st',), 'northwestern st': ('northwestern_st',), 'sc st': ('s_carolina_st',), 'sam houston st': ('sam_houston',), 'east tennessee st': ('east_tenn_st',), 'dixie st': ('utah_tech',), 'sacramento state': ('sacramento_state',), 'tarleton st': ('tarleton',), 'se missouri state': ('se_missouri_state',), 'st francis ny': ('st_francis_ny', 'st_francis_(ny)'), 'saint francis ny': ('st_francis_ny', 'st_francis_(ny)'), 'long beach': ('long_beach_state',), 'albany ny': ('albany',), 'ualbany': ('albany',), 'citadel': ('the_citadel',), 'charleston': ('charleston',), 'college of charleston': ('charleston',), 'loyola chicago': ('loyola_chicago',), 'umass lowell': ('umass_lowell',), 'uc san diego tritons': ('uc_san_diego',), 'iu indy jaguars': ('iu_indy',), 'houston christian huskies': ('houston_christian',), 'jacksonville state gamecocks': ('jacksonville_state',), 'james madison dukes': ('james_madison',), 'nebraska cornhuskers': ('nebraska',), 'south carolina gamecocks': ('south_carolina',), 'stanford cardinal': ('stanford',), 'texas longhorns': ('texas',), 'unc greensboro spartans': ('nc_greensboro',), 'denver pioneers': ('denver',), 'utsa roadrunners': ('tex_san_antonio',)}
TEAM_ALIASES.update({'colgate raiders': ('colgate',), 'florida int l golden panthers': ('florida_intl',), 'gw revolutionaries': ('george_washington',), 'grand canyon antelopes': ('grand_canyon',), 'idaho vandals': ('idaho',), 'loyola chi ramblers': ('loyola_chicago',), 'tarleton state texans': ('tarleton',), 'west georgia wolves': ('west_georgia',)})
TEAM_MASCOTS = ('fighting leathernecks', 'fighting blue hens', 'fighting cardinals', 'fighting kangaroos', 'fighting squirrels', 'fighting bulldogs', 'fighting dutchmen', 'fighting panthers', 'fighting penguins', 'golden hurricanes', 'bison basketball', 'bison university', 'fighting falcons', 'fighting hornets', 'fighting knights', 'fighting muskies', 'fighting quakers', 'golden grizzlies', 'golden hurricane', 'golden tornadoes', 'princeton tigers', 'rainbow warriors', 'running bulldogs', 'bison athletics', 'fighting camels', 'fighting eagles', 'fighting illini', 'fighting koalas', 'fighting saints', 'fighting tigers', 'golden griffins', 'golden panthers', 'revolutionaries', 'runnin bulldogs', 'scarlet knights', 'thundering herd', 'bison football', 'fighting bears', 'fighting hawks', 'fighting irish', 'fighting lions', 'fighting scots', 'golden flashes', 'golden gophers', 'golden knights', 'mountain hawks', 'mountain lions', 'rainbow wahine', 'running rebels', 'yellow jackets', 'bison college', 'bison players', 'black knights', 'demon deacons', 'fighting bees', 'fighting owls', 'golden eagles', 'nittany lions', 'purple eagles', 'raging cajuns', 'runnin rebels', 'trail blazers', 'bison school', 'bison sports', 'blue raiders', 'boilermakers', 'chanticleers', 'crimson tide', 'golden bears', 'golden bulls', 'golden lions', 'horned frogs', 'leathernecks', 'mountaineers', 'ragin cajuns', 'thunderbirds', 'trailblazers', 'bison squad', 'bison state', 'bison women', 'black bears', 'blue demons', 'blue devils', 'cornhuskers', 'great danes', 'highlanders', 'hilltoppers', 'jackrabbits', 'lumberjacks', 'purple aces', 'red raiders', 'river hawks', 'roadrunners', 'bison club', 'bison herd', 'bison team', 'bisonettes', 'blackbirds', 'buccaneers', 'catamounts', 'commodores', 'green wave', 'hurricanes', 'mean green', 'midshipmen', 'musketeers', 'privateers', 'razorbacks', 'red wolves', 'retrievers', 'sea wolves', 'sun devils', 'volunteers', 'wolverines', 'anteaters', 'bear cats', 'bear kats', 'big green', 'billikens', 'bison men', 'blue gold', 'blue hens', 'blue hose', 'blue jays', 'buffaloes', 'cardinals', 'cavaliers', 'chippewas', 'crusaders', 'explorers', 'gamecocks', 'governors', 'grizzlies', 'hurricane', 'islanders', 'kangaroos', 'longhorns', 'mastodons', 'mavericks', 'minutemen', 'moccasins', 'red flash', 'red foxes', 'red hawks', 'red storm', 'sea hawks', 'seawolves', 'seminoles', 'sky hawks', 'sycamores', 'tar heels', 'terrapins', 'wolf pack', 'bearcats', 'bearkats', 'big blue', 'bluejays', 'buckeyes', 'bulldogs', 'cardinal', 'colonels', 'cyclones', 'dolphins', 'dutchmen', 'hawkeyes', 'hoosiers', 'jayhawks', 'leopards', 'matadors', 'monarchs', 'mustangs', 'paladins', 'panthers', 'patriots', 'peacocks', 'penguins', 'pioneers', 'ramblers', 'redbirds', 'redhawks', 'seahawks', 'shockers', 'skyhawks', 'spartans', 'terriers', 'vaqueros', 'warhawks', 'warriors', 'wildcats', 'wolfpack', 'badgers', 'beavers', 'bengals', 'big red', 'blazers', 'bobcats', 'bonnies', 'broncos', 'cougars', 'cowboys', 'crimson', 'dragons', 'falcons', 'gauchos', 'hatters', 'hornets', 'huskies', 'jaguars', 'jaspers', 'keydets', 'knights', 'ospreys', 'phoenix', 'pirates', 'quakers', 'rockets', 'salukis', 'sooners', 'spiders', 'thunder', 'tommies', 'toreros', 'trojans', 'aggies', 'aztecs', 'bisons', 'broncs', 'bruins', 'camels', 'demons', 'eagles', 'flames', 'flyers', 'friars', 'gators', 'hokies', 'lakers', 'miners', 'orange', 'pilots', 'racers', 'rebels', 'saints', 'sharks', 'tigers', 'titans', '49ers', 'beach', 'bears', 'bison', 'bulls', 'ducks', 'dukes', 'gaels', 'hawks', 'hoyas', 'lions', 'lobos', 'lopes', 'norse', 'pride', 'stags', 'tribe', 'waves', 'aces', 'dons', 'mocs', 'owls', 'rams', 'utes', 'zags', 'zips')

TEAM_ALIASES.update({'american university': ('american_u',), 'hawai i': ('hawaii',), 'lsu new orleans': ('new_orleans',), 'long island university': ('long_island',), 'loyola maryland': ('loyola_md',), 'saint peter s': ("st._peter's",), 'san jos state': ('san_jose_state',), 'seattle u': ('seattle',), 'william mary': ('william_and_mary',), 'loyola chi': ('loyola_chicago',), 'florida int l': ('florida_intl',), 'gw': ('george_washington',), 'st thomas': ('st._thomas_-_minn',), 'st thomas mn': ('st._thomas_-_minn',), 'prairie view a m': ('prairie_view_am',), 'iu indianapolis': ('iu_indy',), 'gcu': ('grand_canyon',), 'fgcu': ('florida_gulf_coast',), 'uc san diego': ('uc_san_diego',), 'queens': ('queens_nc',), 'st francis pa': ('st_francis_pa',), 'loyola md': ('loyola_md',), 'southern indiana': ('southern_indiana',), 'texas a m commerce': ('east_texas_a&m',), 'houston baptist': ('houston_christian',), 'dixie state': ('utah_tech',)})
TEAM_MASCOTS = TEAM_MASCOTS + ('braves', 'lancers', 'vikings', 'rattlers', 'roos', 'greyhounds', 'delta devils', 'chargers', 'colonials', 'coyotes', 'screaming eagles', 'beacons', 'argonauts', 'raiders', 'vandals', 'antelopes', 'texans', 'wolves')

TEAM_ALIASES.update({'cal st bakersfield': ('csu_bakersfield',), 'cal st fullerton': ('cs_fullerton',), 'cal st northridge': ('cs_northridge',), 'miami fl hurricanes': ('miami_florida',), 'texas a m commerce lions': ('east_texas_a&m',), 'saint francis pa red flash': ('st_francis_pa',)})

TEAM_ALIASES.update({"csu northridge": ("cs_northridge",), "csun": ("cs_northridge",), "csu bakersfield": ("csu_bakersfield",), "csu fullerton": ("cs_fullerton",)})

def resolve(name,hist):
    if name in hist: return name
    n=norm(name)
    keys=defaultdict(set)
    for k in sorted(hist):
        if not keys[norm(k)]: keys[norm(k)].add(k)
    def candidates(base):
        if base in keys: return keys[base]
        explicit=set()
        for k in TEAM_ALIASES.get(base,()):
            explicit.update(keys.get(norm(k),set()))
        if explicit: return explicit
        alt=base[:-6]+' st' if base.endswith(' state') else base[:-3]+' state' if base.endswith(' st') else base
        return keys.get(alt,set()) or {v for k in TEAM_ALIASES.get(alt,()) for v in keys.get(norm(k),set())}
    direct=candidates(n)
    if direct: return next(iter(direct)) if len(direct)==1 else None
    if 'ncaab' not in ('ncaab','ncaaf'): return None
    # Prefer the longest recognized mascot; never use fuzzy school-name guesses.
    for mascot in sorted(TEAM_MASCOTS,key=len,reverse=True):
        if n.endswith(' '+mascot):
            found=candidates(n[:-len(mascot)-1])
            if found: return next(iter(found)) if len(found)==1 else None
    return None

def audit_team_names(names, hist):
    return [{'API team': name, 'Historical team': resolve(name,hist) or 'UNMATCHED / AMBIGUOUS'} for name in sorted(set(names))]

def prediction_issue(bundle,h,a,date):
    hist=bundle[2]; last=bundle[4]; missing=[t for t in (h,a) if resolve(t,hist) is None]
    if missing:return 'Unmatched or ambiguous team: '+', '.join(missing)
    hh,aa=resolve(h,hist),resolve(a,hist)
    if hh==aa:return 'Both teams map to the same historical team.'
    if date<=last:return f'Game date is not after historical cutoff ({last.date()}).'
    for t in (hh,aa):
        if len(hist[t])<5:return f'Insufficient history for {t}: fewer than five games.'
        if (date-hist[t][-1][0]).days>300:return f'Stale history for {t}: last game {hist[t][-1][0].date()}.'
    return 'Required model features unavailable; check advanced statistics coverage.'

def predict(bundle,h,a,date,sport):
    models,res,hist,metrics,last,tables=bundle; h=resolve(h,hist); a=resolve(a,hist)
    if not h or not a or h==a:return None
    if date<=last:return None
    if any((date-hist[t][-1][0]).days>300 for t in (h,a)):return None
    x=features(hist,h,a,date)
    if x is None:return None
    if tables:
        extra=dated_features(tables,h,a,date)
        x=x+extra
    mu=np.array([m.predict(np.asarray([x]))[0] for m in models]); draws=res+mu
    # Reconstruct integer scores; enforce nonnegative scores and no final ties except NFL.
    hs=np.maximum(0,np.rint((draws[:,1]+draws[:,0])/2)); aw=np.maximum(0,np.rint((draws[:,1]-draws[:,0])/2))
    if sport!='nfl':
        tie=hs==aw; hs[tie & (draws[:,0]>=0)]+=1; aw[tie & (draws[:,0]<0)]+=1
    return hs-aw,hs+aw,mu

def probabilities(pred,key,point=0,odds=None):
    if pred is None:return None
    margin,total,_=pred[:3]; v=margin if key=='h2h' else margin+point if key=='spreads' else total-point
    w=float(np.mean(v>0)); l=float(np.mean(v<0)); p=float(np.mean(v==0)); 
    if len(pred)>4 and w+l>0:
        w,l,p=direct_blend(pred[:3],pred[4],pred[3].get('_direct',{}),key,point)
    if len(pred)>3 and w+l>0:
        q=float(np.clip(apply_calibrator([w/(w+l)],pred[3].get(key,('raw',None)))[0],1e-6,1-1e-6)); w,l=(1-p)*q,(1-p)*(1-q)
    if len(pred)>3 and odds is not None and w+l>0 and key in pred[3].get('_market_weights',{}):
        b=paired_market_probability(odds)
        if np.isfinite(b):
            weight=pred[3]['_market_weights'][key]; q=weight*w/(w+l)+(1-weight)*b
            w,l=(1-p)*q,(1-p)*(1-q)
    return [(w,l,p),(l,w,p)]

WINDOWS=(5, 10, 25)
import os
from pathlib import Path
from datetime import datetime,timezone,timedelta
import pandas as pd
import requests
import streamlit as st

ROOT=Path(__file__).resolve().parent.parent
@st.cache_resource
def load_model(path,mtime,sport,snapshot_date,advanced_mtimes): return train(path,sport,snapshot_date)
@st.cache_data(ttl=60,show_spinner=False)
def fetch(sport,key,historical=False):
    base='https://api.the-odds-api.com/v4/'+('historical/' if historical else '')+'sports/'+sport+'/odds/'
    params=dict(apiKey=key,regions='us',markets='h2h,spreads,totals',oddsFormat='american')
    if historical:params['date']=(datetime.now(timezone.utc)-timedelta(hours=24)).strftime('%Y-%m-%dT%H:%M:%SZ')
    try:
        r=requests.get(base,params=params,timeout=20)
        if r.status_code!=200:return [],None,f'API HTTP {r.status_code}'
        data=r.json(); return (data.get('data',[]),data.get('timestamp'),None) if historical else (data,None,None)
    except (requests.RequestException,ValueError):return [],None,'Odds API unavailable'
@st.cache_data(ttl=60,show_spinner=False)
def fetch_scores(sport,key):
    try:
        r=requests.get(f'https://api.the-odds-api.com/v4/sports/{sport}/scores/',params={'apiKey':key,'daysFrom':1},timeout=20)
        r.raise_for_status()
        return {g['id']:g for g in r.json()},None
    except (requests.RequestException,ValueError,TypeError,KeyError):
        return {},'Score feed unavailable; started events are not confirmed in play.'

def consensus(game, excluded, market, names, point):
    refs=[]
    diag={"examined":0,"excluded/duplicate":0,"missing paired market":0,"different line":0,"stale/missing timestamp":0,"invalid odds":0}
    seen=set(); now=pd.Timestamp.now(tz='UTC')
    started=pd.Timestamp(game['commence_time'])<=now if game.get('commence_time') else False
    for b in game.get('bookmakers',[]):
        diag['examined']+=1
        if b['key']==excluded or b['key'] in seen: diag['excluded/duplicate']+=1; continue
        seen.add(b['key'])
        m=next((m for m in b.get('markets',[]) if m['key']==market),{})
        outcomes=[next((o for o in m.get('outcomes',[]) if o['name']==n),None) for n in names]
        if any(o is None for o in outcomes) or len(m.get('outcomes',[]))!=2: diag['missing paired market']+=1; continue
        if market!='h2h' and (outcomes[0].get('point')!=point or outcomes[1].get('point')!=(-point if market=='spreads' else point)): diag['different line']+=1; continue
        try:
            stamp=pd.to_datetime(m.get('last_update') or b.get('last_update'),utc=True,errors='coerce')
            if pd.isna(stamp) or not 0 <= (now-stamp).total_seconds() <= (180 if started else 900):diag["stale/missing timestamp"]+=1;continue
            raw=np.array([implied(o['price']) for o in outcomes]); refs.append(raw/raw.sum())
        except (ValueError,TypeError,KeyError): diag["invalid odds"]+=1; continue
    return refs,diag

def movement(game, book, market, outcome, stamp):
    # Session history is observed quotes, not verified opening odds.
    store=st.session_state.setdefault('quote_history', {})
    ident=(game,book,market,outcome['name'])
    history=store.setdefault(ident,[])
    current=(stamp, float(outcome['price']), outcome.get('point'))
    if not history or history[-1][1:]!=current[1:]:
        history.append(current)
        if len(history)>500: history.pop(1)
    first=history[0]; prev=history[-2] if len(history)>1 else None
    return {'First seen odds':odds_text(first[1]),'Previous odds':odds_text(prev[1]) if prev else 'N/A',
            'First seen line':first[2] if first[2] is not None else 'N/A',
            'Previous line':prev[2] if prev and prev[2] is not None else 'N/A',
            'Current line':current[2] if current[2] is not None else 'N/A',
            'Live price change (pp)':100*(implied(current[1])-implied(prev[1])) if prev else 'N/A',
            'Live point change':current[2]-prev[2] if prev and current[2] is not None and prev[2] is not None else 'N/A',
            'Quote time':stamp,'First seen time':first[0]}

import math

def agreement_fields(row):
    names=('Independent','Market','Hybrid','Consensus')
    vals={n:row[n+' %'] for n in names if finite_number(row.get(n+' %')) and 0<=row[n+' %']<=100}
    evs={n:row[n+' EV %'] for n in names if finite_number(row.get(n+' EV %'))}
    gap=max(vals.values())-min(vals.values()) if len(vals)>=2 else None
    benchmark=vals.get('Consensus',vals.get('Market'))
    independent='Independent' in vals and benchmark is not None
    family_gap=abs(vals['Independent']-benchmark) if independent else None
    status='Insufficient distinct input families' if not independent else 'Strong' if gap<=3 else 'Good' if gap<=5 else 'Moderate disagreement' if gap<=10 else 'High disagreement'
    distinct=len({round(v,6) for v in vals.values()})
    pos=sum(v>1e-8 for v in evs.values()); neg=sum(v< -1e-8 for v in evs.values()); zero=len(evs)-pos-neg
    ev_status='Insufficient' if len(evs)<2 else 'All positive' if pos==len(evs) else 'All negative' if neg==len(evs) else 'All break-even' if zero==len(evs) else 'Mixed signs' if pos and neg else 'Mixed / break-even'
    return {'Model agreement':f'{status} ({len(vals)}/4 estimates; correlated inputs)', 'All-model gap (pp)':gap if gap is not None else 'N/A', 'EV agreement':f'{ev_status} ({pos}+ / {neg}- / {zero} flat; {len(evs)}/4)', 'Distinct probability values':distinct, 'Positive EV count':pos, 'Negative EV count':neg, 'Neutral EV count':zero, 'EV gap (pp)':max(evs.values())-min(evs.values()) if len(evs)>=2 else 'N/A', 'Independent comparison available':independent, 'Family gap (pp)':family_gap if independent else 'N/A', 'Input family count':2 if independent else int(bool(vals))}

def finite_number(v):
    return isinstance(v, (int,float,np.number)) and np.isfinite(v)

def market_summary(frame, active):
    rows=frame.to_dict('records')
    if len(rows)!=2: return {}
    a,b=rows; votes={}; counts=[0,0]
    for name in ('Independent','Market','Hybrid','Consensus'):
        x,y=a.get(name+' %'),b.get(name+' %')
        if not (finite_number(x) and finite_number(y)): votes[name]='Unavailable'; continue
        i=0 if x>y+1e-8 else 1 if y>x+1e-8 else None
        votes[name]=rows[i]['Side'] if i is not None else 'Even'
        if i is not None and name in ('Independent','Market'): counts[i]+=1
    x,y=a.get('Model % (no push)'),b.get('Model % (no push)')
    favorite='Unavailable'; advantage='N/A'
    if finite_number(x) and finite_number(y):
        favorite=a['Side'] if x>y+1e-8 else b['Side'] if y>x+1e-8 else 'Even'
        advantage=round(abs(x-y),2)
    evs=[r.get('EV %') for r in rows]
    positive=[r['Side'] for r in rows if finite_number(r.get('EV %')) and r['EV %']>0]
    value=', '.join(positive) if positive else 'No positive EV' if all(finite_number(v) for v in evs) else 'Incomplete EV data'
    return {'Probability agreement':a.get('Model agreement'),'Independent vs market gap (pp)':a.get('Family gap (pp)'),'Input families (not independent votes)':a.get('Input family count'),'Gap (pp)':round(a['All-model gap (pp)'],2) if finite_number(a.get('All-model gap (pp)')) else 'N/A', 'Primary model':a.get('Primary model status',active),'Market statistical weight (%)':a.get('Market statistical weight %','N/A'),'Hybrid statistical weight (%)':a.get('Hybrid statistical weight %','N/A'),'Hybrid weighting status':a.get('Hybrid weight status','N/A'),'Distinct probability values (not independent models)':a.get('Distinct probability values','N/A'),'Higher conditional probability':favorite,'Probability advantage (pp)':advantage,'Statistical / market directional votes (max 2)':f"{a['Side']}: {counts[0]} | {b['Side']}: {counts[1]}",'Positive primary EV':value,'EV agreement — '+str(a['Side']):a.get('EV agreement'),'EV agreement — '+str(b['Side']):b.get('EV agreement'),'Consensus diagnostics':a.get('Consensus diagnostics','N/A'),'Votes by model':votes}

def display_market(frame, label, active):
    for book, pair in frame.groupby('Book',sort=False):
        st.markdown('**'+str(book)+' — '+label+'**')
        summary=market_summary(pair,active)
        votes=summary.pop('Votes by model',{})
        st.table(pd.DataFrame(list(summary.items()),columns=['Market summary','Result']))
        if active in ('Hybrid','Market') and pair.get(active+' weight status',pd.Series(dtype=str)).eq('Market-only fallback').any():
            st.warning('Market-only fallback: statistical weight is zero. Negative EV and repeated E grades are expected at these prices. Select Independent to inspect experimental statistical estimates; these are not validated betting edges.')
        st.caption('Displayed model directions (not independent votes): '+ ' | '.join(f'{k}: {v}' for k,v in votes.items())+'. Models share inputs; agreement is not validated confidence.')
        cols=['Side','Odds','Current line','Implied %','Vig %','Hold %','No-vig %','No-vig odds','Model % (no push)','Model odds','Edge (pp)','Break-even edge (pp)','EV %','EV-only grade','Grade','Primary model status','Grade basis','Model agreement','All-model gap (pp)','EV agreement','EV gap (pp)']
        st.dataframe(pair.reindex(columns=cols).round(2),hide_index=True,use_container_width=True)
        cols=['Side','Independent %','Market %','Hybrid %','Consensus %','Independent EV %','Market EV %','Hybrid EV %','Consensus EV %','Consensus grade','Independent base grade','Independent adjusted grade','Market base grade','Market adjusted grade','Hybrid base grade','Hybrid adjusted grade','Consensus base grade','Consensus adjusted grade','Market statistical weight %','Hybrid statistical weight %','Market weight status','Hybrid weight status','Model agreement','Distinct probability values','EV agreement','Positive EV count','Negative EV count','Neutral EV count','EV gap (pp)','Extreme model EV flag']
        st.dataframe(pair.reindex(columns=cols).round(2),hide_index=True,use_container_width=True)
        with st.expander(label+' — live line movement'):
            cols=['Side','Book','First seen odds','Previous odds','Odds','First seen line','Previous line','Current line','Live point change','Live price change (pp)','Quote time','First seen time','Prior odds','Prior line','Line movement','Price movement (pp)','Snapshot']
            st.dataframe(pair.reindex(columns=cols).round(2),hide_index=True,use_container_width=True)
        with st.expander(label+' — all model details'):
            st.dataframe(pair.round(2),hide_index=True,use_container_width=True)

def render(sport):
    st.set_page_config(page_title=sport.upper()+' Predictions',layout='wide')
    refresh=st.sidebar.checkbox('Auto refresh every 60 seconds',value=False)
    if refresh and hasattr(st,'fragment'):
        st.fragment(run_every=60)(_render_body)(sport)
    else:
        _render_body(sport)


def show_advanced_sources(sport, hist):
    with st.expander('Advanced statistics — current CSV inventory'):
        st.caption('Undated season snapshots are displayed separately; they are not historical prediction inputs.')
        for filename, team, cols in ADVANCED[sport]:
            try:
                d = pd.read_csv(ROOT / filename)
                missing = sorted(set([team]+cols)-set(d.columns))
                if missing:
                    st.warning(f'{filename}: missing columns {missing}'); continue
                d = d.dropna(subset=[team]).copy()
                d['Historical team match'] = d[team].map(lambda n: resolve(str(n), hist) or 'UNMATCHED / AMBIGUOUS')
                st.write(f'{filename}: {len(d)} rows; {(d["Historical team match"] != "UNMATCHED / AMBIGUOUS").sum()} matched rows')
                st.dataframe(d[[team]+cols+['Historical team match']], hide_index=True)
            except (OSError, ValueError) as exc:
                st.warning(f'{filename}: {exc}')


@st.cache_data(ttl=21600, show_spinner=False)
def external_stats(season, source, key=''):
    if source == 'NBA API':
        from nba_api.stats.endpoints import leaguedashteamstats
        return leaguedashteamstats.LeagueDashTeamStats(season=f'{season}-{str(season+1)[-2:]}', measure_type_detailed_defense='Advanced', timeout=30).get_data_frames()[0]
    if source == 'NFLverse':
        import nflreadpy as nfl
        return pd.DataFrame(nfl.load_team_stats([season]).to_dicts())
    if source == 'SportsDataverse':
        from sportsdataverse.mbb import load_mbb_team_boxscore
        data=load_mbb_team_boxscore(seasons=[season+1])
        return pd.DataFrame(data.to_dicts()) if hasattr(data,'to_dicts') else pd.DataFrame(data)
    if not key:
        raise ValueError('Set CFBD_API_KEY in your environment or Streamlit secrets.')
    if source == 'CollegeFootballData':
        url='https://api.collegefootballdata.com/stats/season'
        params={'year':season}
    elif source == 'CollegeBasketballData':
        url='https://api.collegebasketballdata.com/stats/team/season'
        params={'season':season+1}
    else:
        raise ValueError('Unknown source')
    response=requests.get(url,params=params,headers={'Authorization':'Bearer '+key},timeout=30)
    response.raise_for_status()
    data=response.json()
    if not isinstance(data,list): raise ValueError('Unexpected API response format')
    return pd.json_normalize(data)

def show_external_stats(sport):
    sources={'nba':['NBA API'],'nfl':['NFLverse'],'ncaaf':['CollegeFootballData'],'ncaab':['CollegeBasketballData','SportsDataverse']}[sport]
    with st.expander('External statistics API — connection and data preview'):
        st.caption('Fetched statistics are cached for six hours. Preview only: not yet trained prediction features.')
        source=st.selectbox('Statistics provider',sources,key=sport+'_provider')
        now=datetime.now(timezone.utc)
        default=now.year if now.month>= (10 if sport in ('nba','ncaab') else 8) else now.year-1
        season=int(st.number_input('Season starting year',min_value=2000,max_value=now.year,value=default,key=sport+'_api_season'))
        key=os.getenv('CFBD_API_KEY','')
        try: key=st.secrets.get('CFBD_API_KEY',key)
        except Exception: pass
        if st.button('Load / test statistics API',key=sport+'_api_load'):
            try:
                with st.spinner('Retrieving statistics...'):
                    frame=external_stats(season,source,key if source.startswith('College') else '')
                if frame.empty: st.warning('Provider returned no records; connection not validated.')
                else:
                    st.success(f'{source}: {len(frame)} records received.')
                    st.dataframe(frame,hide_index=True)
            except Exception as exc:
                # Avoid printing request URLs or credentials.
                st.error(f'{source} request failed ({type(exc).__name__}). Check installation, provider availability and API permissions.')

def _render_body(sport):
    st.title(sport.upper()+' Predictions')
    path=ROOT/f'{sport}_betting_data.csv'
    if not path.exists():st.error('No CSV data found.');return
    snapshot=os.getenv(sport.upper()+'_ADVANCED_AS_OF','').strip() or None
    try:
        mtimes=tuple((p.name,p.stat().st_mtime) for p in sorted(ROOT.glob(sport+'*_history.csv')))
        bundle,engines,report=load_model(str(path),path.stat().st_mtime,sport,snapshot,mtimes)
    except (ValueError,OSError) as exc:
        st.warning(f'Advanced model unavailable: {exc}. Using historical baseline.')
        st.error('Correct the historical advanced CSV inputs before training.');return
    st.caption('Dated advanced CSV inputs loaded; missing or stale observations remain missing.' if bundle[-1] else 'Dated advanced CSV inputs unavailable; baseline only.')
    st.caption(f'Historical results through {bundle[-2].date()}. Historical rolling form, scoring volatility, trend and workload features; experimental validation-selected score ensemble (XGBoost, histogram boosting, ridge); no live injuries or roster updates. PLAY disabled until independently validated.')
    show_advanced_sources(sport, bundle[2])
    show_external_stats(sport)
    with st.expander('Chronological holdout results'):
        st.json(bundle[3]); st.json(report)
    st.caption('Market and Hybrid use historical quoted ML, spread and total; quote timing is unverified. Residuals and probability calibration use separate chronological periods; raw, Platt, beta and isotonic calibration compete on validation Brier score; ROI is exploratory, not validated. Market and Hybrid probabilities use calibration-period learned market weights when paired odds are available; independent probabilities remain separate. Opening movement and consensus are not training inputs.')
    active=st.selectbox('Primary pregame model',['Independent','Hybrid','Market'], help='Independent is an experimental statistical estimate. Hybrid may fall back to market-only when validation rejects its statistical component.')
    key=os.getenv('ODDS_API_KEY','')
    try:key=st.secrets.get('ODDS_API_KEY',key)
    except Exception:pass
    st.header("Pregame and In-Play Games")
    if not key:st.warning('Set ODDS_API_KEY to retrieve live odds.');return
    games,_,err=fetch(SPORTS[sport],key)
    if err:st.warning(err);return
    with st.expander('Team-name audit — all games returned by Odds API',expanded=True):
        audit=audit_team_names([g[k] for g in games for k in ('home_team','away_team')],bundle[2])
        st.write(f"Matched {sum(x['Historical team'] != 'UNMATCHED / AMBIGUOUS' for x in audit)} of {len(audit)} API teams")
        st.dataframe(pd.DataFrame(audit),hide_index=True)
        if any(x['Historical team']=='UNMATCHED / AMBIGUOUS' for x in audit):
            unresolved=[x for x in audit if x['Historical team']=='UNMATCHED / AMBIGUOUS']
            st.error(f'{len(unresolved)} unresolved API team names — predictions withheld for affected games only.')
            st.dataframe(pd.DataFrame(unresolved),hide_index=True)
        elif audit:st.success('All team names in this API response resolved. Identity still requires alias review.')
        else:st.warning('No API teams returned; audit not verified.')
    if st.button('Audit all scheduled API teams (no odds credits)'):
        try:
            response=requests.get(f'https://api.the-odds-api.com/v4/sports/{SPORTS[sport]}/events',params={'apiKey':key},timeout=20)
            response.raise_for_status()
            events=response.json()
            if not isinstance(events,list): raise ValueError('Unexpected events response')
            rows=audit_team_names([g[k] for g in events for k in ('home_team','away_team')],bundle[2])
            failures=[r for r in rows if r['Historical team']=='UNMATCHED / AMBIGUOUS']
            st.write(f'Scheduled team audit: {len(rows)-len(failures)}/{len(rows)} resolved; {len(failures)} unresolved. Empty results do not verify coverage.')
            st.dataframe(pd.DataFrame(failures or rows),hide_index=True)
            st.download_button('Download scheduled team audit CSV',pd.DataFrame(rows).to_csv(index=False),file_name=f'{sport}_team_audit.csv',mime='text/csv')
        except (requests.RequestException,ValueError,KeyError,TypeError):
            st.warning('Scheduled team audit unavailable; check API access. No coverage claim made.')
    historical,stamp,err=fetch(SPORTS[sport],key,True) if st.checkbox('Show 24-hour historical snapshot',value=False) else ([],None,None)
    if err:st.warning(err)
    old={g['id']:g for g in historical}; books=sorted({b['key'] for g in games for b in g.get('bookmakers',[])})
    if not books:st.warning('No live odds.');return
    book=st.selectbox('Sportsbook',books+['All sportsbooks']); rankings=[]
    st.caption('Live movement compares successive observed quotes in this browser session; first seen is not opening. Optional 24-hour snapshot is separate.')
    st.caption('Positive model grades are provisional and capped until validation; EV-only grades remain in details.')
    st.caption('Consensus excludes the evaluated sportsbook, uses identical lines and fresh quotes (3 minutes live, 15 minutes pregame). Grades are provisional. Push-adjusted consensus EV uses the selected model push estimate when available. Live EV is market-based, not independent XGBoost. No PLAY signals until validated.')
    mode=st.radio('Game status',['All','Pregame','In-play / started'],horizontal=True)
    scores,score_error=fetch_scores(SPORTS[sport],key)
    if score_error: st.warning(score_error)
    if st.button('Refresh odds and scores'):
        fetch.clear(); fetch_scores.clear(); st.rerun()
    now=pd.Timestamp.now(tz='UTC')
    shown=0
    for g in games:
        score=scores.get(g['id'],{})
        if score.get('completed') is True: continue
        started=pd.Timestamp(g['commence_time']) <= now
        if mode=='Pregame' and started: continue
        if mode=='In-play / started' and not started: continue
        shown+=1
        date=pd.Timestamp(g['commence_time']).tz_convert('America/New_York').tz_localize(None).normalize(); h=g['home_team']; a=g['away_team']; st.subheader(f'{a} @ {h}'); st.caption(g['commence_time']+' UTC timestamp')
        st.caption(('IN PLAY (score feed)' if score.get('scores') and started else 'STARTED — live status unconfirmed') if started else 'PREGAME')
        if started:
            values={x.get('name'):x.get('score') for x in (score.get('scores') or [])}
            st.write(f"Score: {a} {values.get(a,'N/A')} — {h} {values.get(h,'N/A')}")
            st.caption(f"Score updated: {score.get('last_update') or 'N/A'}")
            st.info('Live market-consensus EV is shown when at least three other books quote the same line. Independent in-game XGBoost remains unavailable.')
        pred=None if started else predict(bundle,h,a,date,sport)
        if pred is None and not started:st.warning('Model N/A: '+prediction_issue(bundle,h,a,date))
        elif pred is not None:st.caption('Independent score projection available; see model-specific projections below.')
        game_rows=[]
        for b in g.get('bookmakers',[]):
            selected=b['key']
            predictions={} if started else engine_predictions(bundle,engines,h,a,date,sport,book_quote(b,h,a))
            if pred is not None and 'Independent' not in predictions: predictions['Independent']=(*pred,engines['Independent'][2])
            primary=predictions.get(active)
            if book!='All sportsbooks' and selected!=book: continue
            if predictions:
                projection_rows=[]
                for name, prediction in predictions.items():
                    margins, totals = prediction[:2]
                    margin,total=float(np.mean(margins)),float(np.mean(totals))
                    probs=probabilities(prediction,'h2h')
                    q=probs[0][0]/(probs[0][0]+probs[0][1]) if probs[0][0]+probs[0][1]>0 else np.nan
                    score_fav=h if margin>0 else a if margin<0 else 'Even'
                    prob_fav=h if q>0.5 else a if q<0.5 else 'Even' if np.isfinite(q) else 'Unavailable'
                    projection_rows.append({'Model':name,'Home score':(total+margin)/2,'Away score':(total-margin)/2,'Home margin':margin,'Total':total,'Score favorite':score_fav,'ML probability favorite':prob_fav,'Home ML % (no push)':100*q,'Consistency':'Different favorites — review' if score_fav!=prob_fav else 'Same favorite'})
                st.caption(f'{selected}: score means from simulated outcomes; calibrated ML probabilities may differ. Home: {h}; Away: {a}.')
                st.dataframe(pd.DataFrame(projection_rows).round(2),hide_index=True,use_container_width=True)

            if not started and primary is None: st.caption(f'{selected}: {active} unavailable — '+('complete paired ML/spread/total required' if active in ('Market','Hybrid') and book_quote(b,h,a) is None else 'historical team/date coverage or model training unavailable'))
            
            ob=next((b for b in old.get(g['id'],{}).get('bookmakers',[]) if b['key']==selected),{})
            for key,label in [('h2h','Moneyline'),('spreads','Puckline' if sport=='nhl' else 'Spread'),('totals','Total')]:
                m=next((m for m in b['markets'] if m['key']==key),{}); names=[h,a] if key!='totals' else ['Over','Under']; outcomes=[next((o for o in m.get('outcomes',[]) if o['name']==n),None) for n in names]
                if any(o is None for o in outcomes) or len(m.get('outcomes',[]))!=2:continue
                p=outcomes[0].get('point',0)
                if key!='h2h' and (outcomes[1].get('point')!=(-p if key=='spreads' else p)):continue
                try:rows=market_math([o['price'] for o in outcomes],probabilities(primary,key,p,[o['price'] for o in outcomes]))
                except ValueError:st.caption('Invalid odds');continue
                rows=select_play(rows, validated=False)
                refs,diag=consensus(g,selected,key,names,p)
                for i,r in enumerate(rows):
                    r['Book']=selected
                    for model_name in ['Independent','Market','Hybrid']:
                        pp=probabilities(predictions.get(model_name, pred if model_name=='Independent' else None),key,p,[o['price'] for o in outcomes])
                        if pp is None:
                            r[model_name+' %']='N/A'; r[model_name+' EV %']='N/A'; r[model_name+' fair odds']='N/A'
                        else:
                            w,l,push=pp[i]; q=w/(w+l) if w+l else np.nan
                            r[model_name+' %']=100*q; r[model_name+' EV %']=100*(w*(1/implied(outcomes[i]['price'])-1)-l); r[model_name+' fair odds']=american(q)
                    vals=[r[n+' %'] for n in ['Independent','Market','Hybrid'] if isinstance(r[n+' %'],(float,int))]
                    r['Model disagreement (pp)']=max(vals)-min(vals) if len(vals)>1 else 'N/A'
                    r['EV-only grade']=r['Grade']
                    if isinstance(r['EV %'],(int,float)) and r['EV %']>0:
                        # Conservative cap until out-of-sample profitability and calibration are established.
                        if r['Grade'] in ('A+','A','A-','B+','B','B-'):r['Grade']='C+'
                        if len(vals)<2 or max(vals)-min(vals)>5 or r['EV %']>=30:r['Grade']='C-'
                    r['Grade basis']='Provisional; positive grades capped for unvalidated models' if not started else 'No live XGBoost'
                    r['Consensus books']=len(refs)
                    r['Consensus diagnostics']=f'{len(refs)}/3 minimum eligible; '+', '.join(f'{k}: {v}' for k,v in diag.items())
                    r['Break-even edge (pp)']=r['Model % (no push)']-r['Implied %'] if finite_number(r['Model % (no push)']) else 'N/A'
                    r['Consensus %']=100*float(np.median([v[i] for v in refs])) if len(refs)>=3 else 'N/A'
                    conditional=100*(r['Consensus %']/100/implied(outcomes[i]['price'])-1) if len(refs)>=3 else 'N/A'
                    r['Consensus EV (conditional) %']=conditional
                    r['Consensus disagreement (pp)']=100*float(np.ptp([v[i] for v in refs])) if len(refs)>=3 else 'N/A'
                    push_possible=(key=='h2h' and sport=='nfl') or (key!='h2h' and float(p).is_integer())
                    adjusted='N/A' if push_possible else conditional
                    if push_possible and primary is not None and len(refs)>=3:
                        push=probabilities(primary,key,p,[o['price'] for o in outcomes])[i][2]
                        adjusted=conditional*(1-push)
                    r['Consensus EV (push adjusted) %']=adjusted
                    r['Consensus EV %']=adjusted
                    r['Consensus EV basis']='Model-estimated push adjustment' if push_possible and isinstance(adjusted,(int,float)) else 'No push possible' if not push_possible and len(refs)>=3 else 'Push probability unavailable' if len(refs)>=3 else 'Insufficient eligible books'
                    r['Consensus EV-only grade']=grade(adjusted) if isinstance(adjusted,(int,float)) else 'N/A'
                    r['Consensus grade']=provisional_grade(adjusted,r['Consensus disagreement (pp)'],len(refs)) if isinstance(adjusted,(int,float)) else 'N/A'
                    r.update(agreement_fields(r))
                    for model_name in ('Market','Hybrid'):
                        prediction=predictions.get(model_name)
                        weight=prediction[3].get('_market_weights',{}).get(key) if prediction is not None and len(prediction)>3 else None
                        r[model_name+' statistical weight %']=100*weight if finite_number(weight) else 'N/A'
                        r[model_name+' weight status']='Market-only fallback' if weight==0 else 'Learned blend' if finite_number(weight) else 'Unavailable'
                    for model_name in ('Independent','Market','Hybrid','Consensus'):
                        value=r.get(model_name+' EV %')
                        r[model_name+' base grade']=grade(value) if finite_number(value) else 'N/A'
                    r['EV-only grade']=grade(r['EV %']) if finite_number(r.get('EV %')) else 'N/A'
                    r['Grade'],r['Grade basis']=quality_grade(r,report.get(active,{}).get(key,{}))
                    r['Primary model status']=active if not started else 'Unavailable (live)'
                    if not started and active in ('Hybrid','Market') and r.get(active+' weight status')=='Market-only fallback':
                        r['Primary model status']=active+' — market-only benchmark'
                        r['Grade basis']='Market-only fallback; no validated statistical edge'
                    for name in ('Independent','Market','Hybrid'):
                        candidate=dict(r, **{'EV %':r.get(name+' EV %')})
                        r[name+' adjusted grade'],_=quality_grade(candidate,report.get(name,{}).get(key,{}))
                    r['Consensus adjusted grade']=r['Consensus grade']
                    warnings=[]
                    extreme=[n for n in ('Independent','Market','Hybrid','Consensus') if finite_number(r.get(n+' EV %')) and abs(r[n+' EV %'])>=30]
                    if extreme: warnings.append('Extreme EV (absolute EV ≥30%): '+', '.join(extreme))
                    if isinstance(r['All-model gap (pp)'],(int,float)) and r['All-model gap (pp)']>10: warnings.append('High model disagreement (>10 pp)')
                    r['Extreme model EV flag']='REVIEW — '+ '; '.join(warnings) if warnings else ''
                om=next((m for m in ob.get('markets',[]) if m['key']==key),{})
                for o,r in zip(outcomes,rows):
                    r.update(movement(g['id'],selected,key,o,m.get('last_update') or b.get('last_update') or now.isoformat()))
                    r['Side']=o['name']+(f" {o['point']:+g}" if key=='spreads' else f" {o['point']:g}" if key=='totals' else '')
                    oo=next((x for x in om.get('outcomes',[]) if x['name']==o['name']),{}); r['Prior odds']=odds_text(oo.get('price')); r['Prior line']=oo.get('point','N/A'); r['Line movement']=f"{o['point']-oo['point']:+g}" if 'point' in o and 'point' in oo else 'N/A'; r['Price movement (pp)']=100*(implied(o['price'])-implied(oo['price'])) if oo.get('price') else 'N/A'; r['Snapshot']=stamp or 'N/A'; rankings.append(dict(r,Game=f'{a} @ {h}',Market=label))
                game_rows.extend(dict(r,Market=label) for r in rows)
        if game_rows:
            frame=pd.DataFrame(game_rows)
            labels=['Moneyline','Puckline' if sport=='nhl' else 'Spread','Total']
            for label,tab in zip(labels,st.tabs(labels)):
                with tab:
                    subset=frame[frame['Market']==label]
                    if subset.empty: st.info('No paired market available.')
                    else: display_market(subset,label,active if not started else "Unavailable (live)")
        st.divider()
    if not shown: st.info('No matching events with available odds.')
    st.header('Experimental pregame EV rankings — '+active)
    for label in ['Moneyline','Puckline' if sport=='nhl' else 'Spread','Total','Overall']:
        st.subheader(label); r=[x for x in rankings if isinstance(x['EV %'],(float,int)) and (label=='Overall' or x['Market']==label)]; st.dataframe(pd.DataFrame(sorted(r,key=lambda x:x['EV %'],reverse=True)).reindex(columns=['Game','Market','Side','Book','Odds','No-vig %','Model % (no push)','EV %','EV-only grade','Grade','Primary model status','Grade basis','Model agreement','All-model gap (pp)','EV agreement']).round(2),hide_index=True,use_container_width=True)

    st.header('Market-consensus EV rankings (pregame and live; push adjusted where supported)')
    for label in ['Moneyline','Puckline' if sport=='nhl' else 'Spread','Total','Overall']:
        st.subheader(label)
        r=[x for x in rankings if isinstance(x.get('Consensus EV %'),(float,int)) and (label=='Overall' or x['Market']==label)]
        st.dataframe(pd.DataFrame(sorted(r,key=lambda x:x['Consensus EV %'],reverse=True)).reindex(columns=['Game','Market','Side','Book','Odds','No-vig %','Consensus %','Consensus EV %','Consensus grade','Model agreement','All-model gap (pp)','EV agreement','Extreme model EV flag']).round(2),hide_index=True,use_container_width=True)

if __name__ == "__main__":
    render('ncaab')
