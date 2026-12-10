"""Configuration and chronological data preparation."""
from __future__ import annotations
import os, json, re, math, time, hashlib, gc, itertools
from dataclasses import dataclass, asdict, field
from pathlib import Path
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss,
    log_loss, accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, roc_curve)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):
        return lambda f: f

EPS = 1e-6
FAMILIES = ['BKT', 'DKT', 'SAKT']
FEATURE_NAMES = ['user_rate', 'skill_rate', 'log_user_attempts', 'log_skill_attempts',
                 'recent_5', 'recent_20', 'repeat_item_rate', 'log_item_attempts']

@dataclass
class Config:
    profile: str = 'smoke'  # smoke is explicitly synthetic, never a fallback.
    resume_run: str | None = None
    interaction_path: str = 'data/raw/train.csv'
    question_path: str = 'data/raw/questions.csv'
    output_root: str = 'runs/kt_rebuild'
    source_label: str = 'source_question_response_data'
    domain: str = 'source'
    data_origin: str = 'REAL'
    seed: int = 2027
    sample_users: int = 20_000
    split_fractions: tuple = (.70, .05, .05, .20)  # train, tune, calibrate, test
    final_seeds: tuple = (42, 43, 44)
    neural_trials: int = 6
    epochs: int = 25
    patience: int = 4
    batch_size: int = 64
    warmup: int = 32
    bkt_restarts: int = 5
    bkt_em_iterations: int = 60
    crossfit_folds: int = 3
    bootstrap_reps: int = 500
    subgroup_bootstrap_reps: int = 200
    min_subgroup_users: int = 30
    min_subgroup_rows: int = 500
    failure_auc_drop: float = .03
    num_workers: int = 2
    allow_simulated_target_training: bool = False

    def __post_init__(self):
        if self.profile not in {'smoke','standard','thorough'}:
            raise ValueError('profile must be smoke, standard or thorough')
        if self.profile == 'smoke':
            self.sample_users, self.neural_trials, self.epochs = 100, 2, 2
            self.final_seeds, self.patience, self.batch_size = (42,43), 1, 16
            self.bkt_restarts, self.bkt_em_iterations = 2, 12
            self.bootstrap_reps, self.subgroup_bootstrap_reps = 20, 10
            self.min_subgroup_users, self.min_subgroup_rows = 2, 10
            self.data_origin = 'SIMULATED'
        elif self.profile == 'thorough':
            self.neural_trials, self.epochs, self.patience = 14, 40, 6
            self.final_seeds = (41,42,43,44,45)
            self.bkt_restarts, self.bkt_em_iterations = 10, 100
            self.bootstrap_reps, self.subgroup_bootstrap_reps = 1000, 300
        if len(self.split_fractions) != 4 or not np.isclose(sum(self.split_fractions),1):
            raise ValueError('Four split fractions must sum to one')

def dump_json(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    def cast(x):
        if isinstance(x,(np.integer,np.floating)): return x.item()
        if isinstance(x,np.ndarray): return x.tolist()
        if isinstance(x,Path): return str(x)
        raise TypeError(type(x).__name__)
    path.write_text(json.dumps(value,indent=2,default=cast,allow_nan=False)+'\n')

def parse_tags(value):
    if isinstance(value,(list,tuple,np.ndarray)): tokens=list(map(str,value))
    elif pd.isna(value): tokens=[]
    else: tokens=re.split(r'[\s;,|]+',str(value).strip())
    return list(dict.fromkeys(x for x in tokens if x and x not in {'-1','nan','None'})) or ['UNKNOWN']

def normalise_bank(bank):
    bank=bank.copy()
    if 'item_id' not in bank:
        col=next((c for c in ['question_id','content_id'] if c in bank),None)
        if col is None: raise ValueError('Question metadata needs item_id or question_id')
        bank['item_id']=bank[col].astype(str)
    bank['item_id']=bank['item_id'].astype(str)
    if bank.item_id.duplicated().any(): raise ValueError('Question IDs must be unique')
    tags=next((c for c in ['skill_tags','tags','tag_list','skill_id'] if c in bank),None)
    if tags is None: raise ValueError('Question metadata needs tags, skill_tags or skill_id')
    bank['tag_list']=bank[tags].map(parse_tags)
    if 'skill_id' not in bank: bank['skill_id']=bank.tag_list.map(lambda x:x[0])
    bank['skill_id']=bank.skill_id.astype(str)
    for i,r in bank.iterrows():
        if r.skill_id not in r.tag_list: bank.at[i,'tag_list']=[r.skill_id]+r.tag_list
    part=next((c for c in ['part','topic'] if c in bank),None)
    bank['part']=bank[part].fillna('UNKNOWN').astype(str) if part else bank.skill_id
    return bank.reset_index(drop=True)

def normalise_records(frame, bank, origin=None):
    frame=frame.copy()
    aliases={'learner_id':['user_id','student_id'],'item_id':['content_id','question_id'],
             'actual':['answered_correctly','correct']}
    for target, options in aliases.items():
        if target not in frame:
            source=next((x for x in options if x in frame),None)
            if source is not None: frame[target]=frame[source]
    if 'content_type_id' in frame: frame=frame.loc[frame.content_type_id.eq(0)].copy()
    required=['learner_id','item_id','actual','timestamp']
    if not set(required).issubset(frame): raise ValueError(f'Records need {required}')
    if frame[required].isna().any().any(): raise ValueError('Missing required response values')
    for c in ['learner_id','item_id']:frame[c]=frame[c].astype(str)
    frame['actual']=pd.to_numeric(frame.actual,errors='raise')
    if not frame.actual.isin([0,1]).all(): raise ValueError('actual must be binary')
    frame['actual']=frame.actual.astype('int8')
    if not set(frame.item_id).issubset(bank.item_id):
        missing=set(frame.item_id)-set(bank.item_id)
        raise ValueError(f'{len(missing)} response question IDs lack metadata; examples {list(missing)[:4]}')
    if 'event_id' not in frame:
        source=next((c for c in ['row_id','interaction_id'] if c in frame),None)
        frame['event_id']=frame[source].astype(str) if source else np.arange(len(frame)).astype(str)
    else: frame['event_id']=frame.event_id.astype(str)
    if frame.event_id.duplicated().any(): raise ValueError('Duplicate event_id would double-count responses')
    if pd.api.types.is_numeric_dtype(frame.timestamp):
        frame['_time']=pd.to_numeric(frame.timestamp,errors='raise')
    else: frame['_time']=pd.to_datetime(frame.timestamp,utc=True,errors='raise').astype('int64')
    frame['_tie']=np.arange(len(frame))
    frame=frame.sort_values(['learner_id','_time','_tie'],kind='stable').reset_index(drop=True)
    lookup=bank.set_index('item_id')
    if 'skill_id' in frame and not frame.skill_id.astype(str).eq(frame.item_id.map(lookup.skill_id)).all():
        raise ValueError('Recorded skill IDs disagree with the question register')
    frame['skill_id']=frame.item_id.map(lookup.skill_id)
    frame['position']=frame.groupby('learner_id',sort=False).cumcount().astype('int32')
    detected=next((c for c in ['qa_data_origin','data_origin'] if c in frame),None)
    if detected is not None:
        frame['data_origin']=frame[detected].fillna('UNVERIFIED').astype(str).str.upper()
        if origin is not None: frame=frame.loc[frame.data_origin.eq(origin)].copy().reset_index(drop=True)
    elif origin is not None: frame['data_origin']=origin
    frame['position']=frame.groupby('learner_id',sort=False).cumcount().astype('int32')
    return frame

def synthetic_data(seed=2027,n_users=100):
    rng=np.random.default_rng(seed)
    bank=pd.DataFrame([{'item_id':f'q{i}', 'skill_id':f'KC{i%5+1:02}',
        'skill_tags':f'KC{i%5+1:02}', 'part':f'part{i%3}', 'correct_answer':'A'} for i in range(40)])
    rows=[];difficulties=rng.normal(0,1,len(bank))
    for u in range(n_users):
        ability=rng.normal();n=int(rng.integers(24,45))
        for j in range(n):
            item=int(rng.integers(len(bank)))
            p=1/(1+np.exp(-(ability+.015*j-difficulties[item])))
            rows.append({'learner_id':f'synthetic_{u:04}', 'item_id':f'q{item}',
                'timestamp':j*1000,'actual':int(rng.random()<p), 'data_origin':'SIMULATED'})
    bank=normalise_bank(bank)
    return normalise_records(pd.DataFrame(rows),bank,'SIMULATED'),bank

def load_data(cfg):
    if cfg.profile=='smoke': return (*synthetic_data(cfg.seed,cfg.sample_users),{'format':'generated_smoke'})
    path=Path(cfg.interaction_path);qp=Path(cfg.question_path)
    if not path.exists() or not qp.exists():
        raise FileNotFoundError('Set interaction_path and question_path. Missing real files do not trigger synthetic data.')
    bank=normalise_bank(pd.read_csv(qp))
    rng=np.random.default_rng(cfg.seed)
    if path.is_dir():
        files=sorted(path.glob('u*.csv'))
        if not files: files=sorted(path.glob('*.csv'))
        chosen=rng.choice(len(files),min(cfg.sample_users,len(files)),replace=False)
        correct=bank.set_index('item_id').correct_answer.astype(str).str.lower()
        frames=[]
        for i in chosen:
            f=pd.read_csv(files[int(i)]);f['learner_id']=files[int(i)].stem
            f['item_id']=f.question_id.astype(str)
            f['actual']=f.user_answer.astype(str).str.lower().eq(f.item_id.map(correct)).astype('int8')
            f['event_id']=[f'{files[int(i)].stem}:{j}' for j in range(len(f))]
            frames.append(f)
        frame=pd.concat(frames,ignore_index=True);kind='official_per_learner_csv'
    else:
        columns=pd.read_csv(path,nrows=0).columns
        uid=next((x for x in ['learner_id','user_id','student_id'] if x in columns),None)
        if uid is None: raise ValueError('No learner identifier column')
        users=set()
        for c in pd.read_csv(path,usecols=[uid],chunksize=1_000_000):users.update(c[uid].dropna().astype(str))
        user_list=np.array(sorted(users));chosen=set(rng.choice(user_list,min(cfg.sample_users,len(user_list)),replace=False))
        frames=[];offset=0
        # Never read current answer choices or current response latency as neural features.
        allowed=set([uid,'item_id','content_id','question_id','actual','answered_correctly','correct',
                     'timestamp','row_id','interaction_id','event_id','content_type_id','skill_id',
                     'data_origin','qa_data_origin','qa_phase','phase'])
        for c in pd.read_csv(path,usecols=lambda c:c in allowed,chunksize=500_000):
            if 'event_id' not in c and 'row_id' not in c and 'interaction_id' not in c:
                c['event_id']=np.arange(offset,offset+len(c)).astype(str)
            offset+=len(c)
            frames.append(c.loc[c[uid].astype(str).isin(chosen)].copy())
        frame=pd.concat(frames,ignore_index=True);kind='single_interaction_csv'
    if cfg.domain=='sfla':
        provenance=next((c for c in ['qa_data_origin','data_origin'] if c in frame),None)
        if provenance is None: raise ValueError('SFLA responses require explicit data_origin values')
        if not cfg.allow_simulated_target_training:cfg.data_origin='REAL'
        phase=next((c for c in ['qa_phase','phase'] if c in frame),None)
        if phase is not None:frame=frame.loc[frame[phase].eq('practice')].copy()
    data=normalise_records(frame,bank,cfg.data_origin)
    if data.learner_id.nunique()<20: raise ValueError('At least 20 learners are required for four disjoint groups')
    keep=['learner_id','item_id','actual','timestamp','event_id','skill_id','position','data_origin']
    manifest={'format':kind,'interaction_path':str(path.resolve()),'question_path':str(qp.resolve()),
        'source_label':cfg.source_label,'sample_seed':cfg.seed,'learners':int(data.learner_id.nunique()),
        'rows':len(data),'sha256_sample':hashlib.sha256(pd.util.hash_pandas_object(data[keep],index=False).values.tobytes()).hexdigest()}
    return data,bank,manifest

def split_learners(data,cfg):
    users=np.array(sorted(data.learner_id.unique()));np.random.default_rng(cfg.seed).shuffle(users)
    a,b,c=(int(round(len(users)*f)) for f in cfg.split_fractions[:3])
    groups=[users[:a],users[a:a+b],users[a+b:a+b+c],users[a+b+c:]]
    if any(len(g)<2 for g in groups):raise ValueError('A split has fewer than two learners; increase the sample')
    parts={name:data.loc[data.learner_id.isin(u)].reset_index(drop=True)
           for name,u in zip(['train','tune','calibrate','test'],groups)}
    ledger=[]
    for name,part in parts.items():
        if part.loc[part.position.gt(0),'actual'].nunique()!=2: raise ValueError(f'{name} needs both outcomes')
        ledger.extend({'learner_id':u,'split':name} for u in part.learner_id.unique())
    return parts,pd.DataFrame(ledger)

def prefix_features(frame):
    """All personal features stop strictly before the target's observed outcome."""
    u=frame.groupby('learner_id',sort=False)
    k=frame.groupby(['learner_id','skill_id'],sort=False)
    q=frame.groupby(['learner_id','item_id'],sort=False)
    nu=u.cumcount();nk=k.cumcount();nq=q.cumcount()
    su=u.actual.cumsum()-frame.actual;sk=k.actual.cumsum()-frame.actual;sq=q.actual.cumsum()-frame.actual
    recent=[]
    for width in [5,20]:
        recent.append(u.actual.transform(lambda s:s.shift(1).rolling(width,min_periods=1).mean()).fillna(.5))
    return np.column_stack([(su+1)/(nu+2),(sk+1)/(nk+2),np.log1p(nu)/10,
        np.log1p(nk)/8,recent[0],recent[1],(sq+1)/(nq+2),np.log1p(nq)/8]).astype('float32')

def question_statistics(train):
    g=float(train.actual.mean());s=train.groupby('item_id').actual.agg(['sum','count'])
    return {'global_rate':g,'rates':((s['sum']+20*g)/(s['count']+20)).to_dict(),
            'counts':s['count'].astype(int).to_dict(),
            'skill_counts':train.skill_id.value_counts().astype(int).to_dict()}

def question_fingerprint(row):
    fields={c:str(row[c]) for c in ['item_id','skill_id','part']}
    fields['tags']='|'.join(parse_tags(row.get('tag_list',row.get('skill_tags',row.get('tags','UNKNOWN')))))
    for c in ['question_text','option_a','option_b','option_c','option_d','correct_option','correct_answer']:
        if c in row:fields[c]=str(row[c])
    return hashlib.sha256(json.dumps(fields,sort_keys=True).encode()).hexdigest()

def make_metadata(train,bank):
    items={v:i+1 for i,v in enumerate(sorted(bank.item_id.unique()))}
    skills={v:i+1 for i,v in enumerate(sorted(train.skill_id.unique()))}
    tags={v:i+1 for i,v in enumerate(sorted(set(itertools.chain.from_iterable(bank.tag_list))))}
    parts={v:i+1 for i,v in enumerate(sorted(bank.part.unique()))}
    seen=set(train.item_id);seen_parts=set(bank.loc[bank.item_id.isin(seen),'part']);seen_tags=set(itertools.chain.from_iterable(bank.loc[bank.item_id.isin(seen),'tag_list']))
    max_tags=max(map(len,bank.tag_list));table=np.zeros((len(items)+1,max_tags),np.int32)
    part_table=np.zeros(len(items)+1,np.int32);seen_table=np.zeros(len(items)+1,np.float32)
    fingerprints={}
    for _,r in bank.iterrows():
        j=items[r.item_id];t=[tags[x] for x in r.tag_list if x in seen_tags]
        table[j,:len(t)]=t;part_table[j]=parts[r.part] if r.part in seen_parts else 0;seen_table[j]=r.item_id in seen
        fingerprints[r.item_id]=question_fingerprint(r)
    return {'items':items,'skills':skills,'tags':tags,'parts':parts,'tag_table':table.tolist(),
        'part_table':part_table.tolist(),'seen_table':seen_table.tolist(),'item_hashes':fingerprints,
        'question_statistics':question_statistics(train),'feature_names':FEATURE_NAMES,
        'code_version':'2.0','training_learners':int(train.learner_id.nunique())}

def encode_frame(frame,meta):
    return {'items':frame.item_id.map(meta['items']).fillna(0).to_numpy('int32'),
        'skills':frame.skill_id.map(meta['skills']).fillna(0).to_numpy('int32'),
        'y':frame.actual.to_numpy('int8'),'features':prefix_features(frame),
        'starts':np.flatnonzero(np.r_[True,frame.learner_id.to_numpy()[1:]!=frame.learner_id.to_numpy()[:-1]]),
        'frame':frame}


"""BKT forward-backward EM, forgetting, item emissions and an optional response head."""

@njit(cache=True, nogil=True)
def _bkt_expectation(y, group, starts, prior, learn, forget, guess, slip):
    n=len(y);alpha=np.empty((n,2));scale=np.empty(n);ll=0.
    counts=np.zeros((len(guess),4)) # unknown correct/total, known incorrect/total
    initial=0.;trans=np.zeros(4) # 00,01,10,11
    for seq in range(len(starts)):
        left=starts[seq];right=starts[seq+1] if seq+1<len(starts) else n
        p=prior
        for t in range(left,right):
            g=guess[group[t]];s=slip[group[t]]
            e0=g if y[t] else 1-g;e1=1-s if y[t] else s
            a0=(1-p)*e0;a1=p*e1;c=max(a0+a1,1e-100)
            alpha[t,0]=a0/c;alpha[t,1]=a1/c;scale[t]=c;ll+=np.log(c)
            p=alpha[t,0]*learn+alpha[t,1]*(1-forget)
        b0=1.;b1=1.
        for t in range(right-1,left-1,-1):
            v0=alpha[t,0]*b0;v1=alpha[t,1]*b1;den=max(v0+v1,1e-100)
            z0=v0/den;z1=v1/den;k=group[t]
            counts[k,0]+=z0*y[t];counts[k,1]+=z0
            counts[k,2]+=z1*(1-y[t]);counts[k,3]+=z1
            if t==left:initial+=z1
            if t>left:
                g=guess[k];s=slip[k]
                e0=g if y[t] else 1-g;e1=1-s if y[t] else s
                x00=alpha[t-1,0]*(1-learn)*e0*b0/scale[t]
                x01=alpha[t-1,0]*learn*e1*b1/scale[t]
                x10=alpha[t-1,1]*forget*e0*b0/scale[t]
                x11=alpha[t-1,1]*(1-forget)*e1*b1/scale[t]
                total=max(x00+x01+x10+x11,1e-100)
                trans[0]+=x00/total;trans[1]+=x01/total
                trans[2]+=x10/total;trans[3]+=x11/total
                nb0=((1-learn)*e0*b0+learn*e1*b1)/scale[t]
                nb1=(forget*e0*b0+(1-forget)*e1*b1)/scale[t]
                b0,b1=nb0,nb1
    return ll,initial,trans,counts

def fit_skill_em(frame, spec, cfg, seed):
    y=frame.actual.to_numpy('int8')
    starts=np.flatnonzero(np.r_[True,frame.learner_id.to_numpy()[1:]!=frame.learner_id.to_numpy()[:-1]])
    stats=frame.groupby('item_id').actual.agg(['sum','count'])
    if spec['emissions']=='item':
        top=stats.sort_values('count',ascending=False).head(spec.get('max_items',64)).index
        mapping={str(q):str(q) if q in set(top) else 'OTHER' for q in stats.index}
    elif spec['emissions']=='difficulty':
        rate=(stats['sum']+10*frame.actual.mean())/(stats['count']+10)
        ranks=rate.rank(pct=True,method='average')
        mapping={str(q):f'bin_{min(int(r*spec["bins"]),spec["bins"]-1)}' for q,r in ranks.items()}
    else:mapping={str(q):'default' for q in stats.index}
    names=sorted(set(mapping.values()));codes={name:i for i,name in enumerate(names)}
    group=frame.item_id.map(mapping).map(codes).to_numpy('int32')
    strength=float(spec.get('shrinkage',2.));rng=np.random.default_rng(seed)
    best=None
    for restart in range(cfg.bkt_restarts):
        prior=float(rng.uniform(.1,.8));learn=float(rng.uniform(.01,.2))
        forget=float(rng.uniform(.001,.05)) if spec['forgetting'] else 0.
        guess=np.full(len(names),rng.uniform(.15,.35));slip=np.full(len(names),rng.uniform(.08,.25))
        trace=[];last=-np.inf
        for _ in range(cfg.bkt_em_iterations):
            ll,initial,tr,c=_bkt_expectation(y,group,starts,prior,learn,forget,guess,slip)
            penalty=strength*np.sum(.25*np.log(guess)+.75*np.log1p(-guess)
                                    +.15*np.log(slip)+.85*np.log1p(-slip))
            objective=ll+penalty
            trace.append(float(objective))
            if objective-last<1e-5 and len(trace)>2:break
            last=objective
            prior=float(np.clip(initial/max(len(starts),1),EPS,1-EPS))
            learn=float(np.clip(tr[1]/max(tr[0]+tr[1],EPS),EPS,1-EPS))
            forget=float(np.clip(tr[2]/max(tr[2]+tr[3],EPS),EPS,1-EPS)) if spec['forgetting'] else 0.
            gd=c[:,1]+strength;sd=c[:,3]+strength
            g=(c[:,0]+strength*.25)/np.maximum(gd,EPS)
            known=(c[:,3]-c[:,2]+strength*.85)/np.maximum(sd,EPS)
            # Ordered emissions avoid calling a state 'mastered' when it predicts worse performance.
            crossed=g>known
            pooled=(c[:,0]+c[:,3]-c[:,2]+strength*(.25+.85))/np.maximum(gd+sd,EPS)
            g=np.where(crossed,pooled,g);known=np.where(crossed,pooled,known)
            guess=np.clip(g,EPS,1-EPS);slip=np.clip(1-known,EPS,1-EPS)
        final_ll=_bkt_expectation(y,group,starts,prior,learn,forget,guess,slip)[0]
        objective=final_ll+strength*np.sum(.25*np.log(guess)+.75*np.log1p(-guess)
                                         +.15*np.log(slip)+.85*np.log1p(-slip))
        if best is None or objective>best[0]:
            weights=np.bincount(group,minlength=len(names));weights=weights/max(weights.sum(),1)
            best=(objective,{'prior':prior,'learn':learn,'forget':forget,
                'guesses':{name:float(guess[codes[name]]) for name in names},
                'slips':{name:float(slip[codes[name]]) for name in names},
                'item_group':mapping,'default_guess':float(np.dot(weights,guess)),
                'default_slip':float(np.dot(weights,slip)),'objective_trace':trace,
                'fit_responses':len(frame),'restarts':cfg.bkt_restarts})
    return best[1]

def fit_bkt(train, spec, cfg):
    # Each skill remains a separate binary latent mastery process.
    groups=[(str(k),idx) for k,idx in train.groupby('skill_id',sort=True).indices.items()]
    def fit_one(pair):
        skill,indices=pair
        g=train.iloc[indices].reset_index(drop=True)
        if len(g)<10 or g.actual.nunique()<2:
            return skill,None
        seed=cfg.seed+int(hashlib.sha256(skill.encode()).hexdigest()[:6],16)
        return skill,fit_skill_em(g,spec,cfg,seed)
    # Compile once before worker threads start.
    _bkt_expectation(np.array([0,1],np.int8),np.array([0,0],np.int32),np.array([0]),.3,.1,0.,np.array([.25]),np.array([.1]))
    with ThreadPoolExecutor(max_workers=cfg.num_workers) as executor: params=dict(executor.map(fit_one,groups))
    mean=float(train.actual.mean())
    fallback={'prior':float(np.clip((mean-.25)/.65,.01,.99)),'learn':.03,'forget':0.,
        'guesses':{},'slips':{},'item_group':{},'default_guess':.25,'default_slip':.10,
        'fit_responses':0,'fallback':'training-population prior; no skill-specific fit'}
    for s in params:
        if params[s] is None:params[s]=dict(fallback)
    return {'spec':dict(spec),'skills':params,'fallback':fallback,'response_head':None,
            'statistics':question_statistics(train)}

@njit(cache=True,nogil=True)
def _filter_bkt(users,skills,y,pi,learn,forget,guess,slip):
    state=np.full(len(pi),np.nan);out=np.empty(len(y));mastery=np.empty(len(y))
    last=-1
    for i in range(len(y)):
        if users[i]!=last:
            state[:]=np.nan;last=users[i]
        k=skills[i];p=pi[k] if np.isnan(state[k]) else state[k]
        g=guess[i];s=slip[i];correct=p*(1-s)+(1-p)*g
        out[i]=correct;mastery[i]=p
        posterior=(p*(1-s)/max(correct,1e-12)) if y[i] else (p*s/max(1-correct,1e-12))
        state[k]=posterior*(1-forget[k])+(1-posterior)*learn[k]
    return out,mastery

def bkt_raw(frame,model):
    names=sorted(model['skills']);lookup={s:i+1 for i,s in enumerate(names)}
    params=[model['fallback']]+[model['skills'][s] for s in names]
    users=pd.factorize(frame.learner_id,sort=False)[0].astype('int32')
    skills=frame.skill_id.map(lookup).fillna(0).to_numpy('int32')
    g=np.empty(len(frame));s=np.empty(len(frame))
    for skill,indices in frame.groupby('skill_id',sort=False).indices.items():
        p=model['skills'].get(str(skill),model['fallback'])
        groups=frame.iloc[indices].item_id.map(p['item_group'])
        g[indices]=groups.map(p['guesses']).fillna(p['default_guess'])
        s[indices]=groups.map(p['slips']).fillna(p['default_slip'])
    args=[np.array([p[k] for p in params],float) for k in ['prior','learn','forget']]
    return _filter_bkt(users,skills,frame.actual.to_numpy('int8'),*args,g,s)

def logit(p):
    p=np.clip(np.asarray(p),EPS,1-EPS);return np.log(p/(1-p))

def response_features(frame,model,personal=None):
    base,_=bkt_raw(frame,model)
    item=frame.item_id.map(model['statistics']['rates']).fillna(model['statistics']['global_rate']).to_numpy()
    personal=prefix_features(frame) if personal is None else personal
    return np.column_stack([logit(base),logit(item),personal]).astype('float32')

def fit_linear_head(x,y,C):
    mean=x.mean(axis=0);scale=x.std(axis=0);scale[scale<1e-8]=1
    est=LogisticRegression(C=C,max_iter=300,solver='lbfgs')
    est.fit((x-mean)/scale,y)
    return {'mean':mean.tolist(),'scale':scale.tolist(),'coef':est.coef_[0].tolist(),
            'intercept':float(est.intercept_[0]),'C':C}

def linear_predict(x,head):
    z=((x-np.array(head['mean']))/np.array(head['scale']))@np.array(head['coef'])+head['intercept']
    return 1/(1+np.exp(-np.clip(z,-35,35)))

def fit_crossfit_response_head(train,base_spec,cfg,Cs=(.1,1.)):
    users=np.array(sorted(train.learner_id.unique()));x=np.empty((len(train),10),np.float32)
    personal=prefix_features(train)
    kf=KFold(n_splits=cfg.crossfit_folds,shuffle=True,random_state=cfg.seed)
    folds=np.zeros(len(train),np.int8)
    for fold,(tr,va) in enumerate(kf.split(users)):
        train_fold=train.loc[train.learner_id.isin(users[tr])].reset_index(drop=True)
        val_idx=np.flatnonzero(train.learner_id.isin(users[va]))
        heldout=train.iloc[val_idx].reset_index(drop=True)
        fitted=fit_bkt(train_fold,base_spec,cfg)
        x[val_idx]=response_features(heldout,fitted,personal[val_idx]);folds[val_idx]=fold
        print(f'  BKT response-layer cross-fit {fold+1}/{cfg.crossfit_folds}',flush=True)
    keep=train.position.gt(0).to_numpy()
    return {C:fit_linear_head(x[keep],train.loc[keep,'actual'].to_numpy(),C) for C in Cs},folds

def predict_bkt(frame,model):
    if model.get('response_head'):
        return linear_predict(response_features(frame,model),model['response_head'])
    return bkt_raw(frame,model)[0]

def bkt_candidates(cfg):
    base=[{'name':'Standard BKT','emissions':'standard','forgetting':False,'shrinkage':0.},
          {'name':'BKT with forgetting','emissions':'standard','forgetting':True,'shrinkage':2.}]
    if cfg.profile=='smoke':return [base[0],{'name':'BKT with item difficulty','emissions':'difficulty','bins':3,'forgetting':True,'shrinkage':10.}]
    return base+[{'name':f'BKT item groups {bins} shrink {shrink}', 'emissions':'difficulty',
        'bins':bins,'forgetting':True,'shrinkage':shrink} for bins,shrink in [(4,5.),(8,20.)]]+[
        {'name':'BKT item emissions','emissions':'item','max_items':64,'forgetting':True,'shrinkage':20.}]


"""Causal sequence windows, question-aware DKT and SAKT."""

def model_input_names(spec):
    return ['history_token','next_skill']+(['history_item','next_item','features'] if spec['item_aware'] else [])

def window_bounds(encoded,context,warmup=32,mode='blocks',target_rows=None):
    starts=encoded['starts'];stops=np.r_[starts[1:],len(encoded['y'])]
    windows=[]
    if mode=='sliding':
        if target_rows is None:
            target_rows=np.flatnonzero(encoded['frame'].position.gt(0))
        groups=np.searchsorted(starts,target_rows,side='right')-1
        for target,g in zip(target_rows,groups):
            if target<=starts[g]:raise ValueError('Next-response targets need at least one previous interaction')
            windows.append((max(int(starts[g]),int(target)-context),int(target),int(target)+1))
    else:
        warmup=min(warmup,max(1,context//3))
        for start,stop in zip(starts,stops):
            first=int(start)+1
            while first<stop:
                left=max(int(start),first-warmup)
                end=min(int(stop),left+context+1)
                windows.append((left,first,end));first=end
    return np.asarray(windows,dtype='int64').reshape(-1,3)

def assemble_batch(encoded,bounds,spec):
    length=spec['context'];n=len(bounds)
    # Right padding permits the fast cuDNN LSTM path; row maps locate each target.
    offsets=np.arange(length)[None,:]
    present_count=(bounds[:,2]-bounds[:,0]-1)[:,None]
    valid=offsets<present_count
    target=bounds[:,0,None]+1+offsets
    target=np.where(valid,target,0);past=np.maximum(target-1,0)
    skills=encoded['skills'];labels=encoded['y'];items=encoded['items']
    x={'history_token':np.where(valid,2*skills[past]+labels[past]+1,0).astype('int32'),
       'next_skill':np.where(valid,skills[target],0).astype('int32')}
    if spec['item_aware']:
        x.update(history_item=np.where(valid,items[past],0).astype('int32'),
                 next_item=np.where(valid,items[target],0).astype('int32'),
                 features=np.where(valid[...,None],encoded['features'][target],0).astype('float32'))
    score=valid & (target>=bounds[:,1,None])
    y=np.where(score,labels[target],-1).astype('float32')[...,None]
    rows=np.where(score,target,-1)
    return x,y,rows

def window_dataset(encoded,bounds,spec,batch_size,shuffle_seed=None,training=True):
    import tensorflow as tf
    epoch=[0]
    def generate():
        order=np.arange(len(bounds))
        if shuffle_seed is not None:
            np.random.default_rng(shuffle_seed+epoch[0]).shuffle(order);epoch[0]+=1
        for left in range(0,len(order),batch_size):
            x,y,_=assemble_batch(encoded,bounds[order[left:left+batch_size]],spec)
            yield (x,y) if training else x
    shapes={name:tf.TensorSpec((None,spec['context'],8) if name=='features' else (None,spec['context']),
                              tf.float32 if name=='features' else tf.int32) for name in model_input_names(spec)}
    signature=(shapes,tf.TensorSpec((None,spec['context'],1),tf.float32)) if training else shapes
    ds=tf.data.Dataset.from_generator(generate,output_signature=signature)
    ds=ds.apply(tf.data.experimental.assert_cardinality(int(math.ceil(len(bounds)/batch_size))))
    options=tf.data.Options();options.threading.private_threadpool_size=2
    options.threading.max_intra_op_parallelism=2
    return ds.with_options(options).prefetch(1)

def build_neural(meta,spec,training=True):
    import tensorflow as tf
    from tensorflow import keras
    L=spec['context'];K=len(meta['skills']);D=spec['embedding']
    class QuestionEncoder(keras.layers.Layer):
        def __init__(self):
            super().__init__()
            self.item=keras.layers.Embedding(len(meta['items'])+1,spec.get('item_dim',48))
            self.part=keras.layers.Embedding(len(meta['parts'])+1,8)
            self.tag=keras.layers.Embedding(len(meta['tags'])+1,16)
            self.tt=tf.constant(meta['tag_table'],tf.int32)
            self.pt=tf.constant(meta['part_table'],tf.int32)
            self.seen=tf.constant(meta['seen_table'],tf.float32)
        def call(self,ids):
            vector=self.item(ids)*tf.cast(tf.gather(self.seen,ids)[...,None],self.compute_dtype)
            parts=tf.gather(self.pt,ids)
            pv=self.part(parts)*tf.cast(parts[...,None]!=0,self.compute_dtype)
            tags=tf.gather(self.tt,ids);mask=tf.cast(tags[...,None]!=0,self.compute_dtype)
            tv=tf.math.divide_no_nan(tf.reduce_sum(self.tag(tags)*mask,axis=-2),tf.reduce_sum(mask,axis=-2))
            return tf.concat([vector,pv,tv],axis=-1)
    class SelectOutput(keras.layers.Layer):
        supports_masking=True
        def compute_mask(self,inputs,mask=None):return None
        def call(self,tensors):
            logits,target,adjust=tensors
            selected=(logits[..., :1] if spec['family']=='SAKT' else tf.gather(logits,target,axis=2,batch_dims=2)[...,None])
            prior=float(logit(meta['question_statistics']['global_rate']))
            selected=tf.where(target[...,None]>0,selected,tf.cast(prior,selected.dtype))
            return tf.sigmoid(tf.cast(selected+adjust,tf.float32))
    class HistoryMask(keras.layers.Layer):
        def call(self,x):return tf.not_equal(x,0)
    class CausalAttentionMask(keras.layers.Layer):
        def call(self,tokens):
            keep=tf.not_equal(tokens,0)
            lower=tf.linalg.band_part(tf.ones((L,L),tf.int32),-1,0)>0
            return lower[None,:,:] & keep[:,None,:]
    class Position(keras.layers.Layer):
        def __init__(self):
            super().__init__();self.embedding=keras.layers.Embedding(L,D)
        def call(self,x):return x+self.embedding(tf.range(L))[None,:,:]
    class ZeroAdjustment(keras.layers.Layer):
        def call(self,x):return tf.zeros_like(tf.cast(x[...,None],tf.float32))
    inputs={name:keras.Input((L,8) if name=='features' else (L,),
        dtype='float32' if name=='features' else 'int32',name=name) for name in model_input_names(spec)}
    interaction=keras.layers.Embedding(2*(K+1)+1,D,name='completed_interaction_embedding')(inputs['history_token'])
    mask=HistoryMask()(inputs['history_token'])
    encode=QuestionEncoder() if spec['item_aware'] else None
    history=keras.layers.Concatenate()([interaction,encode(inputs['history_item'])]) if encode else interaction
    if spec['family']=='DKT':
        hidden=history
        for layer in range(spec.get('layers',1)):
            hidden=keras.layers.LSTM(spec['hidden'],return_sequences=True,name=f'lstm_{layer}')(hidden,mask=mask)
            hidden=keras.layers.Dropout(spec['dropout'])(hidden)
    elif spec['family']=='SAKT':
        kv=Position()(keras.layers.Dense(D)(history))
        query=keras.layers.Embedding(K+1,D)(inputs['next_skill'])
        if encode:query=keras.layers.Concatenate()([query,encode(inputs['next_item'])])
        query=Position()(keras.layers.Dense(D)(query))
        attn_mask=CausalAttentionMask()(inputs['history_token'])
        hidden=query
        for layer in range(spec.get('layers',1)):
            attention=keras.layers.MultiHeadAttention(num_heads=spec['heads'],key_dim=D//spec['heads'],
                dropout=spec['dropout'],name=f'causal_attention_{layer}')(hidden,kv,key=kv,attention_mask=attn_mask)
            hidden=keras.layers.LayerNormalization(epsilon=1e-6)(hidden+keras.layers.Dropout(spec['dropout'])(attention))
            ff=keras.layers.Dense(spec['hidden'],activation='relu')(hidden)
            ff=keras.layers.Dense(D)(ff)
            hidden=keras.layers.LayerNormalization(epsilon=1e-6)(hidden+keras.layers.Dropout(spec['dropout'])(ff))
    else:raise ValueError(spec['family'])
    logits=keras.layers.Dense(1 if spec['family']=='SAKT' else K+1,name='skill_logits')(hidden)
    adjustment=ZeroAdjustment()(inputs['next_skill'])
    if encode:
        query=keras.layers.Concatenate()([hidden,encode(inputs['next_item']),inputs['features']])
        query=keras.layers.Dense(spec['hidden'],activation='relu')(query)
        query=keras.layers.Dropout(spec['dropout'])(query)
        adjustment=keras.layers.Dense(1,name='question_and_history_adjustment')(query)
    output=SelectOutput()([logits,inputs['next_skill'],adjustment])
    model=keras.Model(inputs,output,name=f'{spec["family"]}_'+('question_aware' if encode else 'standard'))
    if training:
        def masked_bce(y,p):
            keep=tf.cast(y>=0,tf.float32)
            loss=keras.backend.binary_crossentropy(tf.maximum(y,0),tf.clip_by_value(p,EPS,1-EPS))
            return tf.math.divide_no_nan(tf.reduce_sum(keep*loss),tf.reduce_sum(keep))
        model.compile(optimizer=keras.optimizers.Adam(spec['lr'],clipnorm=1.),loss=masked_bce)
    return model

def neural_forward(model,inputs):
    import tensorflow as tf
    function=getattr(model,'_kt_prediction_function',None)
    if function is None:
        signature={name:tf.TensorSpec([None]+list(value.shape[1:]),
            tf.float32 if value.dtype.kind=='f' else tf.int32) for name,value in inputs.items()}
        function=tf.function(lambda x:model(x,training=False),input_signature=[signature])
        model._kt_prediction_function=function
    return function(inputs).numpy()

def predict_neural(model,encoded,spec,mode='sliding',target_rows=None,batch_size=64):
    bounds=window_bounds(encoded,spec['context'],mode=mode,target_rows=target_rows)
    out=np.full(len(encoded['y']),np.nan)
    for left in range(0,len(bounds),batch_size):
        x,_,rows=assemble_batch(encoded,bounds[left:left+batch_size],spec)
        p=neural_forward(model,x)[...,0]
        keep=rows>=0;out[rows[keep]]=p[keep]
    return out

def check_temporal_causality(model,encoded,spec):
    bounds=window_bounds(encoded,spec['context'],mode='blocks')
    x,_,_=assemble_batch(encoded,bounds[:2],spec)
    original=model(x,training=False).numpy()
    perturbed={k:v.copy() for k,v in x.items()}
    actual_length=int(np.count_nonzero(x['history_token'],axis=1).max())
    cut=max(1,min(spec['context']//2,actual_length//2))
    # Flip only response bits in later completed interactions.
    v=perturbed['history_token'][:,cut:]
    perturbed['history_token'][:,cut:]=np.where(v>0,np.where(v%2==0,v-1,v+1),0)
    changed=model(perturbed,training=False).numpy()
    difference=float(np.max(np.abs(original[:,:cut]-changed[:,:cut])))
    if difference>2e-6: raise AssertionError(f'Future-response leakage detected: max change {difference}')
    return difference

def neural_candidates(family,cfg):
    tiny=cfg.profile=='smoke'
    base={'family':family,'context':32 if tiny else 200,'embedding':16 if tiny else 128,
          'hidden':16 if tiny else (64 if family=='DKT' else 128),'heads':2 if tiny else 4,
          'layers':1,'dropout':.1,'lr':5e-4,'item_aware':False,'item_dim':8 if tiny else 48}
    specs=[dict(base)]
    if tiny: return specs+[{**base,'item_aware':True}]
    rng=np.random.default_rng(cfg.seed+(1 if family=='DKT' else 2))
    grid=list(itertools.product([200,400],[128,256],[64,128],[.1,.2],[2e-4,5e-4,1e-3],[1,2]))
    rng.shuffle(grid)
    # The previously effective 200-context item-aware setting is always evaluated.
    specs.append({**base,'item_aware':True})
    seen={json.dumps(s,sort_keys=True) for s in specs}
    for context,emb,hid,drop,lr,layers in grid:
        s={**base,'item_aware':True,'context':context,'embedding':emb,'hidden':hid,
           'dropout':drop,'lr':lr,'layers':layers}
        key=json.dumps(s,sort_keys=True)
        if key not in seen:specs.append(s);seen.add(key)
        if len(specs)>=cfg.neural_trials:break
    return specs

def fit_neural_trial(train,tune,meta,spec,cfg,path,seed):
    import tensorflow as tf
    tf.keras.backend.clear_session();tf.keras.utils.set_random_seed(seed)
    model=build_neural(meta,spec)
    encoded=encode_frame(train,meta);validation=encode_frame(tune,meta)
    train_bounds=window_bounds(encoded,spec['context'],cfg.warmup)
    validation_rows=np.flatnonzero(tune.position.gt(0))
    # Exact sliding context during selection; no last-window-only validation.
    batch=min(cfg.batch_size,32) if spec['family']=='SAKT' and spec['context']>256 else cfg.batch_size
    diagnostics=check_temporal_causality(model,encoded,spec)
    class ValidationAUC(tf.keras.callbacks.Callback):
        def on_epoch_end(self,epoch,logs=None):
            p=predict_neural(self.model,validation,spec,target_rows=validation_rows,batch_size=batch)
            score=roc_auc_score(tune.iloc[validation_rows].actual,p[validation_rows])
            logs['val_auc_exact']=float(score)
            print(f'  {spec["family"]} epoch {epoch+1}: validation AUC {score:.5f}',flush=True)
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    history=model.fit(window_dataset(encoded,train_bounds,spec,batch,seed),epochs=cfg.epochs,verbose=0,shuffle=False,
        callbacks=[ValidationAUC(),tf.keras.callbacks.ModelCheckpoint(str(path),monitor='val_auc_exact',
                   mode='max',save_best_only=True,save_weights_only=True),
                   tf.keras.callbacks.EarlyStopping(monitor='val_auc_exact',mode='max',patience=cfg.patience)])
    best=int(np.argmax(history.history['val_auc_exact']))
    pd.DataFrame(history.history).to_csv(path.with_suffix('.history.csv'),index=False)
    record={'spec':spec,'validation_auc':float(history.history['val_auc_exact'][best]),
            'best_epoch':best+1,'checkpoint':str(path),'causality_max_difference':diagnostics}
    del model
    tf.keras.backend.clear_session();gc.collect()
    return record

def final_neural_training(train,meta,trial,cfg,run_dir):
    import tensorflow as tf
    spec=trial['spec'];encoded=encode_frame(train,meta)
    bounds=window_bounds(encoded,spec['context'],cfg.warmup)
    batch=min(cfg.batch_size,32) if spec['family']=='SAKT' and spec['context']>256 else cfg.batch_size
    paths=[]
    for seed in cfg.final_seeds:
        tf.keras.backend.clear_session();tf.keras.utils.set_random_seed(seed)
        model=build_neural(meta,spec)
        model.fit(window_dataset(encoded,bounds,spec,batch,seed),epochs=trial['best_epoch'],verbose=0,shuffle=False)
        filename=f'{spec["family"].lower()}_seed_{seed}.weights.h5'
        model.save_weights(str(Path(run_dir)/filename));paths.append(filename)
        print(f'Final {spec["family"]} seed {seed} saved ({trial["best_epoch"]} epochs)',flush=True)
        del model
        tf.keras.backend.clear_session();gc.collect()
    return {'spec':spec,'weights':paths,'seeds':list(cfg.final_seeds),'epochs':trial['best_epoch']}

def ensemble_predictions(encoded,meta,artifact,run_dir,batch_size=64,target_rows=None):
    import tensorflow as tf
    all_p=[]
    for filename in artifact['weights']:
        tf.keras.backend.clear_session()
        model=build_neural(meta,artifact['spec'],training=False)
        model.load_weights(str(Path(run_dir)/filename))
        all_p.append(predict_neural(model,encoded,artifact['spec'],target_rows=target_rows,batch_size=batch_size))
        del model
        tf.keras.backend.clear_session();gc.collect()
    probabilities=np.stack(all_p)
    return np.mean(probabilities,axis=0),np.std(probabilities,axis=0),probabilities


"""Calibration, paired uncertainty, stratified errors and operational diagnostics."""

def monotonic_calibrator(y,p):
    from scipy.optimize import minimize
    x=logit(p);y=np.asarray(y)
    def objective(theta):
        z=theta[0]*x+theta[1];prob=1/(1+np.exp(-np.clip(z,-35,35)))
        loss=np.mean(np.logaddexp(0,z)-y*z)+1e-4*(theta[0]-1)**2
        grad=[np.mean((prob-y)*x)+2e-4*(theta[0]-1),np.mean(prob-y)]
        return loss,np.array(grad)
    fit=minimize(objective,[1.,0.],jac=True,method='L-BFGS-B',bounds=[(1e-4,20),(-20,20)])
    if not fit.success: raise RuntimeError(f'Probability calibration failed: {fit.message}')
    return {'slope':float(fit.x[0]),'intercept':float(fit.x[1])}

def apply_calibration(p,calibration):
    if calibration is None:return np.asarray(p)
    z=calibration['slope']*logit(p)+calibration['intercept']
    return 1/(1+np.exp(-np.clip(z,-35,35)))

def youden_threshold(y,p):
    fpr,tpr,t=roc_curve(y,p);ok=np.isfinite(t)
    return float(t[ok][np.argmax(tpr[ok]-fpr[ok])])

def metrics(y,p,threshold=.5):
    y=np.asarray(y);p=np.asarray(p)
    if not np.isfinite(p).all() or ((p<0)|(p>1)).any():raise ValueError('Invalid probability values')
    pred=p>=threshold;tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    bins=np.minimum((p*10).astype(int),9)
    ece=sum(abs(y[bins==b].mean()-p[bins==b].mean())*np.mean(bins==b)
            for b in range(10) if (bins==b).any())
    return {'AUC':float(roc_auc_score(y,p)) if np.unique(y).size==2 else np.nan,
        'Average_precision':float(average_precision_score(y,p)) if y.sum() else np.nan,
        'Accuracy':float(accuracy_score(y,pred)),
        'Balanced_accuracy':float((tp/max(tp+fn,1)+tn/max(tn+fp,1))/2),
        'Precision':float(precision_score(y,pred,zero_division=0)),
        'Recall':float(recall_score(y,pred,zero_division=0)),
        'F1':float(f1_score(y,pred,zero_division=0)),
        'False_positive_rate':float(fp/max(fp+tn,1)),
        'False_negative_rate':float(fn/max(fn+tp,1)),
        'Brier':float(brier_score_loss(y,p)),'Log_loss':float(log_loss(y,p,labels=[0,1])),
        'ECE_10':float(ece),'Threshold':float(threshold),'TP':int(tp),'TN':int(tn),'FP':int(fp),'FN':int(fn)}

def cluster_bootstrap(y,probabilities,users,reps,seed):
    y=np.asarray(y);_,cluster=np.unique(np.asarray(users),return_inverse=True)
    n=int(cluster.max())+1;rng=np.random.default_rng(seed)
    sorted_data={}
    for family,p in probabilities.items():
        order=np.argsort(p,kind='stable')
        edges=np.r_[0,np.flatnonzero(np.diff(np.asarray(p)[order]))+1]
        sorted_data[family]=(cluster[order],y[order],edges)
    boot={f:np.full(reps,np.nan) for f in probabilities}
    for b in range(reps):
        weights=np.bincount(rng.integers(n,size=n),minlength=n)
        for family,(c,ys,edges) in sorted_data.items():
            w=weights[c]
            pos=np.add.reduceat(w*ys,edges);neg=np.add.reduceat(w*(1-ys),edges)
            den=float(pos.sum())*float(neg.sum())
            if den:boot[family][b]=np.dot(pos,np.cumsum(neg)-.5*neg)/den
    return boot

def percentile_interval(values):
    x=np.asarray(values);x=x[np.isfinite(x)]
    return tuple(map(float,np.quantile(x,[.025,.975]))) if len(x)>1 else (np.nan,np.nan)

def analyse_predictions(frame,predictions,thresholds,meta,cfg,out_dir,stage='test',seed_sd=None):
    """One row is one question response; all models use the exact same keys."""
    out=Path(out_dir)/stage;out.mkdir(parents=True,exist_ok=True)
    frame=frame.reset_index(drop=True).copy();y=frame.actual.to_numpy()
    for f,p in predictions.items():
        if len(p)!=len(frame):raise ValueError(f'{f} prediction alignment failed')
        frame[f'{f}_probability']=p
    features=prefix_features(frame) if frame.position.eq(0).any() else None
    stats=meta['question_statistics']
    frame['history_group']=pd.cut(frame.position,[0,5,20,50,100,500,np.inf],
        labels=['1-5','6-20','21-50','51-100','101-500','501+'],include_lowest=True).astype(str)
    skill_cut=float(np.quantile(list(stats['skill_counts'].values()),.25))
    frame['skill_training_count']=frame.skill_id.map(stats['skill_counts']).fillna(0).astype(int)
    frame['skill_frequency_group']=np.where(frame.skill_training_count.eq(0),'unseen',
        np.where(frame.skill_training_count<=skill_cut,'rare','common'))
    frame['item_training_count']=frame.item_id.map(stats['counts']).fillna(0).astype(int)
    frame['item_frequency_group']=pd.cut(frame.item_training_count,[-1,0,20,100,np.inf],
        labels=['unseen','1-20','21-100','101+']).astype(str)
    frame['train_item_success_rate']=frame.item_id.map(stats['rates']).fillna(stats['global_rate'])
    frame['item_difficulty_group']=pd.cut(frame.train_item_success_rate,[0,.4,.7,1.000001],
        labels=['hard','medium','easy'],include_lowest=True).astype(str)
    if seed_sd:
        for f,s in seed_sd.items():frame[f'{f}_seed_sd']=s
    reps=cfg.bootstrap_reps if stage=='test' else min(cfg.bootstrap_reps,200)
    boot=cluster_bootstrap(y,predictions,frame.learner_id,reps,cfg.seed+991)
    overall=[]
    for f,p in predictions.items():
        lo,hi=percentile_interval(boot[f])
        for name,cut in [('fixed_0.50',.5),('calibration_selected',thresholds[f])]:
            overall.append({'Family':f,'Rule':name,'Interactions':len(frame),
                'Learners':int(frame.learner_id.nunique()),**metrics(y,p,cut),
                'AUC_CI_low':lo,'AUC_CI_high':hi})
    overall=pd.DataFrame(overall);overall.to_csv(out/'overall_metrics.csv',index=False)
    paired=[]
    for a,b in itertools.combinations(predictions,2):
        lo,hi=percentile_interval(boot[a]-boot[b])
        paired.append({'Model_A':a,'Model_B':b,'AUC_A_minus_B':roc_auc_score(y,predictions[a])-roc_auc_score(y,predictions[b]),
            'Paired_CI_low':lo,'Paired_CI_high':hi,'CI_excludes_zero':bool(lo>0 or hi<0)})
    pd.DataFrame(paired).to_csv(out/'paired_model_differences.csv',index=False)
    strata=[]
    for dimension in ['history_group','skill_frequency_group','item_frequency_group','item_difficulty_group']:
        for name,indices in frame.groupby(dimension,sort=False).indices.items():
            part=frame.iloc[indices];part_y=part.actual.to_numpy()
            adequate=(part.learner_id.nunique()>=cfg.min_subgroup_users and len(part)>=cfg.min_subgroup_rows and part.actual.nunique()==2)
            local={f:np.asarray(p)[indices] for f,p in predictions.items()}
            sb=cluster_bootstrap(part_y,local,part.learner_id,cfg.subgroup_bootstrap_reps,cfg.seed+93) if adequate else {}
            for f,p in local.items():
                m=metrics(part_y,p,thresholds[f])
                delta=roc_auc_score(y,predictions[f])-m['AUC']
                lo,hi=percentile_interval(sb[f]) if adequate else (np.nan,np.nan)
                strata.append({'Family':f,'Dimension':dimension,'Group':str(name),
                    'Interactions':len(part),'Learners':int(part.learner_id.nunique()),
                    'Positive_rate':float(part.actual.mean()),'Adequate_for_screen':adequate,
                    'AUC_drop':delta,'Potential_failure':bool(adequate and delta>=cfg.failure_auc_drop),
                    **m,'AUC_CI_low':lo,'AUC_CI_high':hi})
    strata=pd.DataFrame(strata);strata.to_csv(out/'stratified_metrics.csv',index=False)
    strata.loc[strata.Potential_failure].to_csv(out/'failure_modes.csv',index=False)
    disagreements=[]
    for a,b in itertools.combinations(predictions,2):
        ap,bp=np.asarray(predictions[a]),np.asarray(predictions[b]);delta=np.abs(ap-bp)
        disagree=(ap>=thresholds[a])!=(bp>=thresholds[b])
        frame[f'{a}_{b}_absolute_difference']=delta
        frame[f'{a}_{b}_class_disagreement']=disagree
        disagreements.append({'Model_A':a,'Model_B':b,'Mean_absolute_difference':float(delta.mean()),
            'P90_absolute_difference':float(np.quantile(delta,.9)),'Class_disagreement_rate':float(disagree.mean())})
    pd.DataFrame(disagreements).to_csv(out/'model_disagreement.csv',index=False)
    cases=[];calibration=[]
    for f,p in predictions.items():
        p=np.asarray(p)
        mistake=(p>=thresholds[f])!=y
        selected=frame.loc[mistake].copy();selected['Family']=f
        selected['Confidence_in_wrong_class']=np.where(selected.actual.eq(0),selected[f'{f}_probability'],1-selected[f'{f}_probability'])
        cases.append(selected.sort_values('Confidence_in_wrong_class',ascending=False).head(100))
        for b in range(10):
            mask=(np.minimum((p*10).astype(int),9)==b)
            if mask.any():calibration.append({'Family':f,'Bin':b,'Rows':int(mask.sum()),
                'Mean_prediction':float(p[mask].mean()),'Observed_correctness':float(y[mask].mean())})
    pd.concat(cases,ignore_index=True).to_csv(out/'confident_error_examples.csv',index=False)
    pd.DataFrame(calibration).to_csv(out/'reliability_bins.csv',index=False)
    frame.to_csv(out/'common_predictions.csv',index=False)
    dump_json(out/'analysis_definitions.json',{'rare_skill_max_training_count':skill_cut,
        'rare_skill_rule':'at or below the 25th percentile of training skill counts; unseen reported separately',
        'failure_auc_drop':cfg.failure_auc_drop,'min_users':cfg.min_subgroup_users,'min_rows':cfg.min_subgroup_rows,
        'interpretation':'exploratory overlapping subgroup screens; no multiplicity-adjusted causal or fairness claims',
        'calibration_bins':10,'bootstrap_unit':'learner','bootstrap_repetitions':reps})
    make_figures(overall,strata,pd.DataFrame(calibration),pd.DataFrame(disagreements),out)
    return overall,strata,frame

def make_figures(overall,strata,reliability,disagreements,out):
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'figure.dpi':120})
    table=overall.loc[overall.Rule.eq('calibration_selected')]
    fig,axes=plt.subplots(1,3,figsize=(12,3.4))
    for ax,metric in zip(axes,['AUC','Balanced_accuracy','Brier']):
        ax.bar(table.Family,table[metric],color=['#333333','#777777','#BBBBBB'])
        if metric=='AUC':
            errors=np.vstack([np.maximum(0,table.AUC-table.AUC_CI_low),np.maximum(0,table.AUC_CI_high-table.AUC)])
            ax.errorbar(np.arange(len(table)),table.AUC,yerr=errors,fmt='none',color='black',capsize=4)
        ax.set_title(metric.replace('_',' '));ax.set_ylim(0,1 if metric!='Brier' else max(.25,float(table.Brier.max())*1.2))
    fig.tight_layout();fig.savefig(Path(out)/'primary_performance.png',dpi=220);plt.close(fig)
    fig,ax=plt.subplots(figsize=(5,4));ax.plot([0,1],[0,1],'--',color='gray')
    for f,g in reliability.groupby('Family',sort=False):ax.plot(g.Mean_prediction,g.Observed_correctness,'o-',label=f)
    ax.set(xlim=(0,1),ylim=(0,1),xlabel='Predicted probability',ylabel='Observed correctness');ax.legend()
    fig.tight_layout();fig.savefig(Path(out)/'reliability.png',dpi=220);plt.close(fig)
    g=strata.loc[strata.Dimension.eq('history_group')].copy()
    order=['1-5','6-20','21-50','51-100','101-500','501+']
    fig,ax=plt.subplots(figsize=(7.5,4))
    for family,t in g.groupby('Family',sort=False):
        t=t.set_index('Group').reindex([x for x in order if x in set(t.Group)])
        ax.plot(t.index,t.AUC,'o-',label=family)
    ax.set(xlabel='Recorded prior interactions',ylabel='AUC');ax.legend();fig.tight_layout()
    fig.savefig(Path(out)/'history_strata.png',dpi=220);plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,3.5))
    ax.bar(disagreements.Model_A+' vs '+disagreements.Model_B,disagreements.Class_disagreement_rate,color='#555555')
    ax.set(ylabel='Fraction of different class decisions',ylim=(0,1));fig.tight_layout()
    fig.savefig(Path(out)/'disagreement.png',dpi=220);plt.close(fig)
    history=strata.loc[strata.Dimension.eq('history_group')]
    fig,axes=plt.subplots(1,2,figsize=(11,3.6))
    for ax,metric in zip(axes,['False_positive_rate','False_negative_rate']):
        for family,t in history.groupby('Family',sort=False):
            t=t.set_index('Group').reindex([x for x in order if x in set(t.Group)])
            ax.plot(t.index,t[metric],'o-',label=family)
        ax.set(title=metric.replace('_',' '),xlabel='Recorded prior interactions',ylim=(0,1));ax.legend()
    fig.tight_layout();fig.savefig(Path(out)/'stratified_error_types.png',dpi=220);plt.close(fig)

def policy_recommendations(strata,stage,meta):
    failed=strata.loc[strata.Potential_failure]
    conditions=sorted(set(failed.Dimension))
    return {'evidence_stage':stage,'source_domain_only':meta.get('domain')!='sfla',
        'source_failure_dimensions':conditions,
        'design_actions':{
          'history_group':'Use diagnostic coverage and an interpretable fallback during cold start.',
          'skill_frequency_group':'Require minimum evidence per skill and show uncertainty for sparse skills.',
          'item_frequency_group':'Keep expert difficulty for new items until target responses support ranking.',
          'item_difficulty_group':'Check item wording and separate question difficulty from mastery.'},
        'always':['Do not copy source item embeddings or numerical mastery thresholds into SFLA.',
                  'Select recommendation rules on real SFLA validation responses.',
                  'Log the pre-answer prediction, selected model, candidate scores and decision reason.',
                  'Evaluate usability and learning gains separately from response prediction AUC.'],
        'status':'Engineering proposals; target-domain educational effects are untested'}


"""Validation tuning, final refitting, independent calibration and saved inference."""

def create_run(cfg,data,bank,parts,ledger,manifest):
    from datetime import datetime,timezone
    fingerprint={'sample':hashlib.sha256(pd.util.hash_pandas_object(
        data[['learner_id','item_id','actual','event_id','position']],index=False).values.tobytes()).hexdigest(),
        'questions':hashlib.sha256(bank.drop(columns=['tag_list']).to_json(orient='records').encode()).hexdigest()}
    if cfg.resume_run:
        run=Path(cfg.resume_run).expanduser().resolve()
        previous=json.loads((run/'config.json').read_text())
        current=json.loads(json.dumps(asdict(cfg)))
        for conf in [previous,current]:conf.pop('resume_run',None)
        if previous!=current:raise ValueError('Resume requires the same configuration; use a new run for changed settings')
        if json.loads((run/'input_fingerprint.json').read_text())!=fingerprint:
            raise ValueError('Input data or question metadata changed; refusing to reuse checkpoints')
        print('Resuming checked run:',run,flush=True)
        return run
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+str(time.time_ns())[-6:]
    run=Path(cfg.output_root)/(cfg.profile+'_'+stamp);run.mkdir(parents=True)
    dump_json(run/'config.json',asdict(cfg));dump_json(run/'data_manifest.json',manifest)
    dump_json(run/'input_fingerprint.json',fingerprint)
    ledger.to_csv(run/'learner_split_ledger.csv',index=False)
    summary=pd.DataFrame([{'Split':name,'Learners':part.learner_id.nunique(),'Responses':len(part),
        'Next_response_targets':int(part.position.gt(0).sum()),'Correct_rate':float(part.actual.mean())}
        for name,part in parts.items()])
    summary.to_csv(run/'data_split_summary.csv',index=False)
    dump_json(run/'question_register.json',json.loads(bank.drop(columns=['tag_list']).to_json(orient='records')))
    print(summary.to_string(index=False));print('Run directory:',run.resolve(),flush=True)
    return run

def tune_bkt(train,tune,cfg,run):
    directory=Path(run)/'tuning';directory.mkdir(exist_ok=True)
    rows=[];best_base=None
    mask=tune.position.gt(0).to_numpy();y=tune.loc[mask,'actual'].to_numpy()
    for i,spec in enumerate(bkt_candidates(cfg)):
        start=time.perf_counter();cached=directory/f'bkt_trial_{i}.json'
        model=json.loads(cached.read_text()) if cached.exists() else fit_bkt(train,spec,cfg)
        score=roc_auc_score(y,predict_bkt(tune,model)[mask])
        record={'Family':'BKT','Variant':spec['name'],'Validation_AUC':float(score),
                'Fit_seconds':time.perf_counter()-start,'Spec':spec,'Response_C':None}
        rows.append(record);dump_json(directory/f'bkt_trial_{i}.json',model)
        print(spec['name'],f'validation AUC {score:.5f}',flush=True)
        if best_base is None or score>best_base[0]:best_base=(score,spec,model)
    score,spec,base=best_base
    heads,folds=fit_crossfit_response_head(train,spec,cfg)
    pd.DataFrame({'event_id':train.event_id,'response_layer_fold':folds}).to_csv(directory/'bkt_crossfit_ledger.csv',index=False)
    for C,head in heads.items():
        fitted={**base,'response_head':head}
        score=roc_auc_score(y,predict_bkt(tune,fitted)[mask])
        rows.append({'Family':'BKT','Variant':spec['name']+' + item and ability response layer',
            'Validation_AUC':float(score),'Fit_seconds':np.nan,'Spec':spec,'Response_C':C})
        print('BKT response layer',C,f'validation AUC {score:.5f}',flush=True)
    table=pd.DataFrame([{k:v for k,v in r.items() if k!='Spec'} for r in rows])
    table.to_csv(directory/'bkt_validation_trials.csv',index=False)
    selected=max(rows,key=lambda r:r['Validation_AUC'])
    dump_json(directory/'bkt_selected.json',json.loads(pd.Series(selected).to_json()))
    return selected,table

def tune_neural(family,train,tune,meta,cfg,run):
    rows=[]
    for i,spec in enumerate(neural_candidates(family,cfg)):
        start=time.perf_counter()
        cache=Path(run)/'tuning'/f'{family.lower()}_trial_{i}.json'
        checkpoint=Path(run)/'tuning'/f'{family.lower()}_trial_{i}.weights.h5'
        if cache.exists() and checkpoint.exists():
            record=json.loads(cache.read_text())
            if record['spec']!=spec:raise ValueError('A cached neural trial does not match its configuration')
            print(f'Reusing completed {family} trial {i}',flush=True)
        else:record=fit_neural_trial(train,tune,meta,spec,cfg,checkpoint,42)
        record.update(Family=family,Variant='question-aware' if spec['item_aware'] else 'standard',
            Validation_AUC=record['validation_auc'],Fit_seconds=time.perf_counter()-start,Trial=i)
        rows.append(record)
        dump_json(Path(run)/'tuning'/f'{family.lower()}_trial_{i}.json',record)
    table=pd.DataFrame([{k:v for k,v in r.items() if k!='spec'} for r in rows])
    table.to_csv(Path(run)/'tuning'/f'{family.lower()}_validation_trials.csv',index=False)
    return max(rows,key=lambda r:r['validation_auc']),table

def final_refit(parts,bank,chosen_bkt,chosen_neural,cfg,run):
    saved=Path(run)/'metadata.json'
    if saved.exists():
        previous=json.loads(saved.read_text())
        if previous.get('final_fit_complete') and all((Path(run)/p).exists()
                for artifact in previous['neural'].values() for p in artifact['weights']):
            print('Reusing the completed final model fits.',flush=True)
            return previous
    train=pd.concat([parts['train'],parts['tune']],ignore_index=True).sort_values(['learner_id','position']).reset_index(drop=True)
    meta=make_metadata(train,bank)
    bkt=fit_bkt(train,chosen_bkt['Spec'],cfg)
    if chosen_bkt['Response_C'] is not None:
        heads,_=fit_crossfit_response_head(train,chosen_bkt['Spec'],cfg,Cs=(float(chosen_bkt['Response_C']),))
        bkt['response_head']=heads[float(chosen_bkt['Response_C'])]
    meta.update(domain=cfg.domain,data_origin=cfg.data_origin,source_label=cfg.source_label,run_id=Path(run).name,
        bkt=bkt,neural={},calibration={},thresholds={},config=asdict(cfg),
        bkt_variant=chosen_bkt['Variant'],fit_scope='train plus tuning learners after configuration selection',
        final_training_responses=len(train),final_training_learners=int(train.learner_id.nunique()))
    for family,trial in chosen_neural.items():meta['neural'][family]=final_neural_training(train,meta,trial,cfg,run)
    meta['final_fit_complete']=True
    dump_json(Path(run)/'metadata.json',meta)
    return meta

def raw_saved_predictions(frame,meta,run,cfg):
    p={'BKT':predict_bkt(frame,meta['bkt'])};sd={};seed_predictions={}
    encoded=encode_frame(frame,meta)
    for family,artifact in meta['neural'].items():
        mean,variation,seeds=ensemble_predictions(encoded,meta,artifact,run,cfg.batch_size)
        p[family]=mean;sd[family]=variation;seed_predictions[family]=seeds
    return p,sd,seed_predictions

def calibrate_and_lock(calibrate,meta,cfg,run):
    raw,_,seeds=raw_saved_predictions(calibrate,meta,run,cfg)
    users=np.array(sorted(calibrate.learner_id.unique()));np.random.default_rng(cfg.seed+71).shuffle(users)
    fit_users=set(users[:len(users)//2]);decision_users=set(users[len(users)//2:])
    fit_mask=(calibrate.learner_id.isin(fit_users)&calibrate.position.gt(0)).to_numpy()
    decision_mask=(calibrate.learner_id.isin(decision_users)&calibrate.position.gt(0)).to_numpy()
    if min(int(fit_mask.sum()),int(decision_mask.sum()))<10:raise ValueError('Insufficient independent calibration targets')
    y=calibrate.actual.to_numpy();diagnostics=[];decision_predictions={};decision_sd={}
    for family,p in raw.items():
        cal=monotonic_calibrator(y[fit_mask],p[fit_mask])
        calibrated=apply_calibration(p[decision_mask],cal)
        raw_brier=brier_score_loss(y[decision_mask],p[decision_mask])
        cal_brier=brier_score_loss(y[decision_mask],calibrated)
        # This choice is made before the test set is scored.
        if cal_brier>raw_brier:cal=None
        selected=apply_calibration(p[decision_mask],cal)
        meta['calibration'][family]=cal
        meta['thresholds'][family]=youden_threshold(y[decision_mask],selected)
        decision_predictions[family]=selected
        m=metrics(y[decision_mask],selected,meta['thresholds'][family])
        diagnostics.append({'Family':family,'Calibration':'monotonic logistic' if cal else 'raw',
            'Raw_Brier':float(raw_brier),'Logistic_Brier':float(cal_brier),**m})
        if family in seeds:
            decision_sd[family]=np.std(apply_calibration(seeds[family][:,decision_mask],cal),axis=0)
    decision=calibrate.loc[decision_mask].reset_index(drop=True)
    overall,strata,_=analyse_predictions(decision,decision_predictions,meta['thresholds'],meta,cfg,run,
                                         stage='calibration_decision',seed_sd=decision_sd)
    meta['calibration_decision_learners']=int(decision.learner_id.nunique())
    meta['calibration_decision_rows']=len(decision)
    meta['calibration_diagnostics']=diagnostics
    disagreement=np.ptp(np.column_stack(list(decision_predictions.values())),axis=1)
    meta['disagreement_limit']=float(np.clip(np.quantile(disagreement,.90),.05,.35))
    meta['selected_family_on_calibration']=max(diagnostics,key=lambda r:r['AUC'])['Family']
    meta['engineering_recommendations']=policy_recommendations(strata,'calibration_decision',meta)
    meta['routing_guards']={}
    for family in FAMILIES:
        subset=strata.loc[strata.Family.eq(family)]
        safe=subset.loc[subset.Dimension.eq('history_group') & subset.Adequate_for_screen
                        & ~subset.Potential_failure & subset.ECE_10.le(.15)]
        meta['routing_guards'][family]={'supported_history_groups':list(safe.Group),
            'rare_skill_flag':bool(subset.loc[subset.Dimension.eq('skill_frequency_group')&subset.Group.eq('rare'),'Potential_failure'].any()),
            'evidence':'calibration decision learners only; exploratory guardrails'}
    meta['deployment_eligible']=(meta['domain']=='sfla' and meta['data_origin']=='REAL'
        and meta['final_training_learners']>=50 and meta['calibration_decision_learners']>=15
        and meta['calibration_decision_rows']>=200)
    meta['eligible_ranking_families']=[r['Family'] for r in diagnostics
        if r['AUC']>=.55 and r['ECE_10']<=.15 and r['Brier']<=float(np.mean(y[decision_mask])*(1-np.mean(y[decision_mask])))+.01]
    dump_json(Path(run)/'metadata.json',meta)
    dump_json(Path(run)/'analysis_to_sfla_design.json',meta['engineering_recommendations'])
    pd.DataFrame(diagnostics).to_csv(Path(run)/'calibration_diagnostics.csv',index=False)
    return meta,overall,strata

def evaluate_test(test,meta,cfg,run):
    raw,_,seeds=raw_saved_predictions(test,meta,run,cfg)
    mask=test.position.gt(0).to_numpy();common=test.loc[mask].reset_index(drop=True)
    probabilities={f:apply_calibration(p[mask],meta['calibration'][f]) for f,p in raw.items()}
    sd={f:np.std(apply_calibration(v[:,mask],meta['calibration'][f]),axis=0) for f,v in seeds.items()}
    overall,strata,joined=analyse_predictions(common,probabilities,meta['thresholds'],meta,cfg,run,'test',sd)
    coverage=pd.DataFrame([{'Family':f,'Available_next_response_targets':int(np.isfinite(p[mask]).sum()),
        'Common_targets':int(mask.sum()),'Coverage':float(np.isfinite(p[mask]).mean()),
        'Context':('complete skill history' if f=='BKT' else meta['neural'][f]['spec']['context'])} for f,p in raw.items()])
    coverage.to_csv(Path(run)/'test'/'coverage.csv',index=False)
    seed_rows=[]
    for f,matrix in seeds.items():
        for i,p in enumerate(matrix):seed_rows.append({'Family':f,'Seed':meta['neural'][f]['seeds'][i],
            **metrics(common.actual.to_numpy(),apply_calibration(p[mask],meta['calibration'][f]),meta['thresholds'][f])})
    pd.DataFrame(seed_rows).to_csv(Path(run)/'test'/'seed_metrics.csv',index=False)
    # Test findings are reported; they do not alter selection, thresholds or the active policy.
    dump_json(Path(run)/'test'/'analysis_to_future_research.json',policy_recommendations(strata,'test_exploration',meta))
    return overall,strata,joined

class ModelBundle:
    def __init__(self,run_dir,allow_research=False):
        self.root=Path(run_dir);self.meta=json.loads((self.root/'metadata.json').read_text())
        if not allow_research and not (self.meta.get('deployment_eligible',False)
                and self.meta.get('domain')=='sfla' and self.meta.get('data_origin')=='REAL'):
            raise ValueError('Live ranking requires a validated REAL SFLA run; source or simulated weights are research only')
        self.models={}
        for family,artifact in self.meta['neural'].items():
            self.models[family]=[]
            for filename in artifact['weights']:
                model=build_neural(self.meta,artifact['spec'],training=False)
                model.load_weights(str(self.root/filename));self.models[family].append(model)
        if not allow_research:
            probe_path=self.root/'inference_probe.json'
            if not probe_path.exists():raise ValueError('The run has no verified inference probe')
            probe=json.loads(probe_path.read_text())
            values=self.predict_candidates(probe['history'],pd.DataFrame([probe['question']]))
            for family,expected in probe['expected'].items():
                if not np.isclose(values[family][0],expected,atol=probe['tolerance'],rtol=probe['tolerance']):
                    raise ValueError(f'{family} failed its saved reference prediction')

    def predict_candidates(self,history,candidates,calibrated=True):
        results={f:[] for f in FAMILIES}
        for _,question in candidates.iterrows():
            item=str(question.item_id)
            if (item not in self.meta['items'] or
                ('part' in question and question_fingerprint(question)!=self.meta['item_hashes'].get(item))):
                for f in FAMILIES:results[f].append(np.nan)
                continue
            records=[{'learner_id':'online','item_id':str(r['item_id']),'skill_id':str(r['skill_id']),
                'actual':int(r['actual']),'timestamp':i,'event_id':str(i),'position':i}
                for i,r in enumerate(history)]
            records.append({'learner_id':'online','item_id':item,'skill_id':str(question.skill_id),
                'actual':0,'timestamp':len(records),'event_id':str(len(records)),'position':len(records)})
            frame=pd.DataFrame(records)
            raw={'BKT':float(predict_bkt(frame,self.meta['bkt'])[-1])}
            if len(frame)>1:
                encoded=encode_frame(frame,self.meta)
                for family,models in self.models.items():
                    spec=self.meta['neural'][family]['spec']
                    bounds=window_bounds(encoded,spec['context'],mode='sliding',target_rows=np.array([len(frame)-1]))
                    x,_,_=assemble_batch(encoded,bounds,spec)
                    valid_index=int(np.count_nonzero(x['history_token'][0]))-1
                    raw[family]=float(np.mean([neural_forward(m,x)[0,valid_index,0] for m in models]))
            for f in FAMILIES:
                value=raw.get(f,np.nan)
                results[f].append(float(apply_calibration(value,self.meta['calibration'].get(f))) if calibrated and np.isfinite(value) else value)
        return {f:np.array(values) for f,values in results.items()}

def save_and_check_probe(meta,calibrate,bank,run):
    users=calibrate.groupby('learner_id').size();learner=users.idxmax()
    trace=calibrate.loc[calibrate.learner_id.eq(learner)].reset_index(drop=True)
    target=min(7,len(trace)-1)
    history=trace.iloc[:target][['item_id','skill_id','actual']].to_dict('records')
    question=bank.loc[bank.item_id.eq(trace.iloc[target].item_id)].iloc[[0]]
    bundle=ModelBundle(run,allow_research=True)
    live=bundle.predict_candidates(history,question)
    short=trace.iloc[:target+1].copy()
    cfg=Config(profile='smoke')
    offline,_,_=raw_saved_predictions(short,meta,run,cfg)
    for f in FAMILIES:
        expected=float(apply_calibration(offline[f][-1],meta['calibration'][f]))
        np.testing.assert_allclose(live[f][0],expected,rtol=1e-5,atol=1e-5)
    dump_json(Path(run)/'inference_probe.json',{'history':history,'item_id':str(question.iloc[0].item_id),
        'question':json.loads(question.to_json(orient='records'))[0],
        'expected':{f:float(p[0]) for f,p in live.items()},'tolerance':1e-5})
    print('Saved-model / notebook / live-inference parity passed.',flush=True)

def run_experiment(cfg):
    data,bank,manifest=load_data(cfg);parts,ledger=split_learners(data,cfg)
    run=create_run(cfg,data,bank,parts,ledger,manifest)
    search_meta=make_metadata(parts['train'],bank)
    bkt,bkt_table=tune_bkt(parts['train'],parts['tune'],cfg,run)
    neural={};tables=[bkt_table]
    for family in ['DKT','SAKT']:
        selected,table=tune_neural(family,parts['train'],parts['tune'],search_meta,cfg,run)
        neural[family]=selected;tables.append(table)
    pd.concat(tables,ignore_index=True).to_csv(run/'validation_search_summary.csv',index=False)
    meta=final_refit(parts,bank,bkt,neural,cfg,run)
    meta,_,_=calibrate_and_lock(parts['calibrate'],meta,cfg,run)
    result=evaluate_test(parts['test'],meta,cfg,run)
    save_and_check_probe(meta,parts['calibrate'],bank,run)
    operational_diagnostics(parts['calibrate'],bank,meta,run,cfg)
    print('SIMULATED SMOKE ONLY' if cfg.profile=='smoke' else 'REAL RESPONSE EXPERIMENT',run.resolve(),flush=True)
    return run,meta,result


"""Operational checks and a separate, optional assessment-change analysis."""

def operational_diagnostics(calibrate,bank,meta,run,cfg):
    """Perturb past evidence, never the target answer; use calibration learners."""
    bundle=ModelBundle(run,allow_research=True)
    eligible=np.flatnonzero(calibrate.position.ge(2))
    rng=np.random.default_rng(cfg.seed+810)
    count=min(len(eligible),8 if cfg.profile=='smoke' else 100)
    targets=rng.choice(eligible,count,replace=False)
    rows=[];latencies=[]
    for target in targets:
        learner=calibrate.iloc[target].learner_id
        before=calibrate.iloc[:target]
        history=before.loc[before.learner_id.eq(learner),['item_id','skill_id','actual']].to_dict('records')
        question=bank.loc[bank.item_id.eq(calibrate.iloc[target].item_id)]
        changed=[dict(r) for r in history];changed[-1]['actual']=1-changed[-1]['actual']
        start=time.perf_counter();p=bundle.predict_candidates(history,question)
        latencies.append({'History_length':len(history),'Candidates':1,
            'All_families_ms':(time.perf_counter()-start)*1000})
        noisy=bundle.predict_candidates(changed,question)
        for family in FAMILIES:rows.append({'Family':family,'event_id':str(calibrate.iloc[target].event_id),
            'Prior_interactions':len(history),'Original_probability':float(p[family][0]),
            'Perturbed_probability':float(noisy[family][0]),
            'Absolute_probability_change':float(abs(p[family][0]-noisy[family][0]))})
    out=Path(run)/'operational';out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out/'previous_response_noise_sensitivity.csv',index=False)
    pd.DataFrame(latencies).to_csv(out/'inference_latency.csv',index=False)
    dump_json(out/'interpretation.json',{'data':'calibration learners',
        'perturbation':'flip only the most recent previously completed answer',
        'meaning':'input sensitivity, not a causal learning effect or an estimate of actual input noise',
        'latency_scope':'complete ensemble of all three families, including preprocessing; hardware dependent'})
    return pd.DataFrame(rows),pd.DataFrame(latencies)

def evaluate_learning_changes(csv_path,out_dir):
    data=pd.read_csv(csv_path)
    needed={'learner_id','item_id','actual','timestamp','phase','data_origin'}
    if not needed.issubset(data):raise ValueError(f'Assessment export needs {sorted(needed)}')
    data=data.loc[data.data_origin.eq('REAL')].copy()
    if not data.actual.isin([0,1]).all():raise ValueError('Assessment outcomes must be binary')
    data['timestamp']=pd.to_datetime(data.timestamp,utc=True)
    results=[]
    for user,g in data.groupby('learner_id'):
        pre=g.loc[g.phase.eq('pretest')];post=g.loc[g.phase.eq('posttest')]
        if pre.empty or post.empty:continue
        if pre.item_id.duplicated().any() or post.item_id.duplicated().any():
            raise ValueError('Assessment items cannot be repeated within a phase')
        if set(pre.item_id)&set(post.item_id):raise ValueError('Pretest and posttest must use distinct items')
        if post.timestamp.min()<=pre.timestamp.max():raise ValueError('Posttest must follow the baseline assessment')
        earlier=g.loc[g.timestamp<post.timestamp.min()]
        if set(earlier.item_id)&set(post.item_id):raise ValueError('Posttest items were already exposed')
        results.append({'learner_id':user,'Pretest_items':len(pre),'Posttest_items':len(post),
            'Pretest_accuracy':float(pre.actual.mean()),'Posttest_accuracy':float(post.actual.mean()),
            'Observed_change':float(post.actual.mean()-pre.actual.mean())})
    out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    table=pd.DataFrame(results);table.to_csv(out/'observed_assessment_changes.csv',index=False)
    dump_json(out/'interpretation.json',{'paired_learners':len(table),
        'requirements':'Use reviewed comparable forms, the same forms across participants, and a planned study design.',
        'claim':'Observed score changes are not automatically attributable to this platform or its recommendations.'})
    return table
