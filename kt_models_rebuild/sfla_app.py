"""SFLA learning prototype using the rebuilt experiment's saved model contract."""
from pathlib import Path
import os,json,sqlite3,uuid,time,hashlib,hmac
from datetime import datetime,timezone,timedelta
import numpy as np
import pandas as pd
import streamlit as st
import kt_engine as kt

ROOT=Path(__file__).resolve().parent
BANK_PATH=Path(os.environ.get('SFLA_QUESTION_BANK',str(ROOT/'data/sfla_questions.csv')))
DB_PATH=Path(os.environ.get('SFLA_DATABASE',str(ROOT/'storage/sfla.db')))
MODEL_PATH=os.environ.get('SFLA_MODEL_RUN','').strip()
ORIGIN=os.environ.get('SFLA_DATA_ORIGIN','DEMO').upper()
STUDY=os.environ.get('SFLA_STUDY_ID','sfla_development')
PREREQUISITES={'KC01':[],'KC02':['KC01'],'KC03':[],'KC04':['KC03'],'KC05':['KC03'],
    'KC06':['KC01','KC04'],'KC07':['KC06'],'KC08':['KC03'],'KC09':['KC08'],
    'KC10':[],'KC11':['KC10'],'KC12':['KC10','KC11']}
TITLES={'KC01':'Propositional logic','KC02':'Predicates and quantifiers','KC03':'Set notation',
    'KC04':'Set operations','KC05':'Power sets and Cartesian products','KC06':'Set proofs',
    'KC07':'Mathematical induction','KC08':'Function properties','KC09':'Composition and inverses',
    'KC10':'Matrix operations','KC11':'Linear systems','KC12':'Vectors and linear transformations'}
DEFAULT={'prior':.35,'learn':.10,'forget':0.,'default_guess':.25,'default_slip':.10,
         'item_group':{},'guesses':{},'slips':{}}

def now():return datetime.now(timezone.utc).isoformat()

def connect():
    DB_PATH.parent.mkdir(parents=True,exist_ok=True)
    conn=sqlite3.connect(DB_PATH)
    conn.execute('PRAGMA foreign_keys=ON')
    conn.execute('CREATE TABLE IF NOT EXISTS learners (learner_id TEXT PRIMARY KEY, salt TEXT, pin_hash TEXT, data_origin TEXT, created_at TEXT)')
    conn.execute('''CREATE TABLE IF NOT EXISTS attempts (
      interaction_id INTEGER PRIMARY KEY, event_token TEXT UNIQUE, learner_id TEXT,
      item_id TEXT, skill_id TEXT, selected_option TEXT, actual INTEGER, timestamp TEXT,
      phase TEXT, mode TEXT, data_origin TEXT, pre_mastery REAL, post_mastery REAL,
      BKT_probability REAL, DKT_probability REAL, SAKT_probability REAL,
      selected_model TEXT, model_version TEXT, decision_reason TEXT, prediction_probability REAL,
      target_probability REAL, disagreement REAL, response_time_seconds REAL,
      study_id TEXT, candidate_scores_json TEXT,
      FOREIGN KEY(learner_id) REFERENCES learners(learner_id))''')
    return conn

def pin_digest(pin,salt):return hashlib.pbkdf2_hmac('sha256',pin.encode(),bytes.fromhex(salt),200000).hex()

def create_learner(pin=None):
    demo=pin is None;uid=('demo_' if demo else 'learner_')+uuid.uuid4().hex[:12]
    salt=os.urandom(16).hex();origin='DEMO' if demo else ORIGIN
    with connect() as c:c.execute('INSERT INTO learners VALUES (?,?,?,?,?)',
        (uid,salt,pin_digest(pin or uuid.uuid4().hex,salt),origin,now()))
    return uid

def authenticate(uid,pin):
    with connect() as c:record=c.execute('SELECT salt,pin_hash FROM learners WHERE learner_id=?',(uid,)).fetchone()
    return bool(record and hmac.compare_digest(pin_digest(pin,record[0]),record[1]))

def load_history(uid):
    with connect() as c:
        return pd.read_sql_query('SELECT * FROM attempts WHERE learner_id=? ORDER BY interaction_id',c,params=(uid,))

@st.cache_data
def read_bank(path,modified):
    bank=kt.normalise_bank(pd.read_csv(path))
    required=['question_text','option_a','option_b','option_c','option_d','correct_option','explanation','review_status','item_role','difficulty']
    if not set(required).issubset(bank):raise ValueError('Question bank is missing required presentation fields')
    if not bank.correct_option.isin(list('ABCD')).all():raise ValueError('Answer keys must be A, B, C or D')
    if 'hint' in bank:bank['hint']=bank['hint'].fillna('').astype(str)
    return bank.loc[bank.review_status.eq('approved')].copy().reset_index(drop=True)

@st.cache_resource
def loaded_bundle(path,modified):return kt.ModelBundle(path)

def active_bundle():
    if not MODEL_PATH:return None,'No real SFLA model run is configured.'
    try:
        path=Path(MODEL_PATH).expanduser().resolve()
        return loaded_bundle(str(path),(path/'metadata.json').stat().st_mtime_ns),'Validated target-domain run loaded.'
    except Exception as e:return None,str(e)

def params_for(skill,bundle):
    return bundle.meta['bkt']['skills'].get(skill,bundle.meta['bkt']['fallback']) if bundle else DEFAULT

def update_mastery(value,actual,p,question):
    group=p['item_group'].get(str(question['item_id']))
    guess=p['guesses'].get(group,p['default_guess']);slip=p['slips'].get(group,p['default_slip'])
    probability=value*(1-slip)+(1-value)*guess
    posterior=value*(1-slip)/max(probability,1e-12) if actual else value*slip/max(1-probability,1e-12)
    after=posterior*(1-p['forget'])+(1-posterior)*p['learn']
    return float(after),float(probability)

def skill_states(history,skills,bundle):
    states={s:params_for(s,bundle)['prior'] for s in skills}
    practice=history.loc[history.phase.eq('practice')] if len(history) else history
    for _,row in practice.iterrows():
        s=row.skill_id;p=params_for(s,bundle)
        states[s]=update_mastery(states.get(s,p['prior']),int(row.actual),p,row)[0]
    return states

def compatible(question,meta):
    return kt.question_fingerprint(question)==meta['item_hashes'].get(str(question['item_id']))

def choose_question(bank,history,states,bundle,phase='practice'):
    if phase!='practice':
        used=set(history.loc[history.phase.eq(phase),'item_id']) if len(history) else set()
        candidates=bank.loc[bank.item_role.eq(phase)&~bank.item_id.isin(used)].sort_values('item_id')
        if candidates.empty:return None
        row=candidates.iloc[0].to_dict();row['_decision']={'reason':'Fixed assessment sequence',
            'mode':phase,'selected_model':'fixed_assessment','candidate_scores':[],
            'probability':None,'BKT':None,'DKT':None,'SAKT':None,'disagreement':None,'model_version':'fixed_assessment'}
        return row
    available=bank.loc[bank.item_role.eq('practice')].copy()
    practice=history.loc[history.phase.eq('practice')] if len(history) else history
    counts=practice.skill_id.value_counts().to_dict() if len(practice) else {}
    attempted=set(practice.item_id) if len(practice) else set()
    new=available.loc[~available.item_id.isin(attempted)]
    mode='focused_practice'
    uncovered=[s for s in sorted(available.skill_id.unique()) if counts.get(s,0)==0]
    if uncovered:
        skill=uncovered[0];mode='diagnostic_coverage'
    else:
        pool=new if len(new) else available
        skill=min(pool.skill_id.unique(),key=lambda s:states.get(s,.35))
        prerequisites=PREREQUISITES.get(skill,[])
        weak=[s for s in prerequisites if s in set(pool.skill_id) and states.get(s,.35)<.55]
        if weak:skill=min(weak,key=lambda s:states.get(s,.35));mode='prerequisite_support'
        if len(practice) and len(practice)%5==0:
            strong=[s for s in pool.skill_id.unique() if states.get(s,0)>=.80 and counts.get(s,0)>=3]
            if strong:
                last=practice.groupby('skill_id').interaction_id.max().to_dict()
                skill=min(strong,key=lambda s:last.get(s,-1));mode='spaced_review'
    candidates=new.loc[new.skill_id.eq(skill)]
    if candidates.empty:candidates=available.loc[available.skill_id.eq(skill)];mode='retrieval_review'
    level='easy' if states.get(skill,.35)<.4 else 'medium' if states.get(skill,.35)<.7 else 'hard'
    preferred=candidates.loc[candidates.difficulty.eq(level)]
    row=(preferred if len(preferred) else candidates).sort_values('item_id').iloc[0].to_dict()
    scores=[];used_model='BKT';reason={
        'diagnostic_coverage':'Build an initial picture across the module topics.',
        'prerequisite_support':'Strengthen a prerequisite before the next topic.',
        'spaced_review':'Revisit a previously strong topic to check retention.',
        'retrieval_review':'Revisit a topic after completing its new questions.',
        'focused_practice':'Practise the topic currently needing the most support.'}[mode]
    probabilities={f:None for f in kt.FAMILIES};disagreement=None;target=.70
    eligible=(bundle is not None and len(practice)>=20 and counts.get(skill,0)>=3
        and skill in bundle.meta['bkt']['skills'])
    if bundle:
        try:
            compatible_bank=candidates.loc[candidates.apply(lambda r:compatible(r,bundle.meta),axis=1)]
            if len(compatible_bank):
                predictions=bundle.predict_candidates(practice.to_dict('records'),compatible_bank)
                valid_families=bundle.meta.get('eligible_ranking_families',[])
                candidates_families=[r for r in bundle.meta['calibration_diagnostics'] if r['Family'] in valid_families]
                history_group=('1-5' if len(practice)<=5 else '6-20' if len(practice)<=20 else
                    '21-50' if len(practice)<=50 else '51-100' if len(practice)<=100 else
                    '101-500' if len(practice)<=500 else '501+')
                candidates_families=[r for r in candidates_families if history_group in
                    bundle.meta.get('routing_guards',{}).get(r['Family'],{}).get('supported_history_groups',[])]
                family=min(candidates_families,key=lambda r:r['Brier'])['Family'] if candidates_families else 'BKT'
                eligible=eligible and bool(candidates_families)
                if eligible and family in valid_families:
                    values=predictions[family]
                    supported=compatible_bank.item_id.map(bundle.meta['question_statistics']['counts']).fillna(0).to_numpy()>=10
                    finite=np.isfinite(values)&supported
                    if finite.any():
                        indices=np.flatnonzero(finite);best=indices[np.argmin(abs(values[finite]-target))]
                        chosen=compatible_bank.iloc[best]
                        model_values=[predictions[f][best] for f in kt.FAMILIES if np.isfinite(predictions[f][best])]
                        disagreement=float(max(model_values)-min(model_values)) if len(model_values)>1 else 0.
                        if disagreement<=bundle.meta.get('disagreement_limit',.25):
                            row=chosen.to_dict();used_model=family
                            reason+=' The question difficulty is matched to your recorded practice.'
                        else:reason+=' The models are uncertain, so another direct check is useful.'
                chosen_frame=pd.DataFrame([row])
                if compatible(row,bundle.meta):
                    chosen_p=bundle.predict_candidates(practice.to_dict('records'),chosen_frame)
                    probabilities={f:float(chosen_p[f][0]) if np.isfinite(chosen_p[f][0]) else None for f in kt.FAMILIES}
                for i,(_,q) in enumerate(compatible_bank.iterrows()):
                    scores.append({'item_id':q.item_id,**{f:float(predictions[f][i]) if np.isfinite(predictions[f][i]) else None for f in kt.FAMILIES}})
        except Exception as e:
            # A model failure never records a fabricated neural prediction.
            reason+=' An evidence-based difficulty estimate is not available for this question.'
            used_model='BKT_fallback'
    _,bkt_probability=update_mastery(states.get(skill,.35),0,params_for(skill,bundle),row)
    if probabilities['BKT'] is None:probabilities['BKT']=bkt_probability
    row['_decision']={'reason':reason,'mode':mode,'selected_model':used_model,
        'candidate_scores':scores,'probability':probabilities.get(used_model) or probabilities['BKT'],
        'disagreement':disagreement,'target_probability':target,
        'model_version':bundle.meta.get('run_id','unknown') if bundle else 'starting_assumptions',**probabilities}
    return row

def record_attempt(uid,question,choice,states,bundle,phase,started,token):
    actual=int(choice==question['correct_option']);skill=question['skill_id']
    before=states.get(skill,params_for(skill,bundle)['prior'])
    after,_=update_mastery(before,actual,params_for(skill,bundle),question)
    d=question['_decision']
    with connect() as c:
        origin=c.execute('SELECT data_origin FROM learners WHERE learner_id=?',(uid,)).fetchone()[0]
        fields=['event_token','learner_id','item_id','skill_id','selected_option','actual','timestamp',
            'phase','mode','data_origin','pre_mastery','post_mastery','BKT_probability','DKT_probability',
            'SAKT_probability','selected_model','model_version','decision_reason','prediction_probability',
            'target_probability','disagreement','response_time_seconds','study_id','candidate_scores_json']
        values=[token,uid,question['item_id'],skill,choice,actual,now(),phase,d['mode'],origin,before,after,
            d['BKT'],d['DKT'],d['SAKT'],d['selected_model'],d['model_version'],
            d['reason'],d['probability'],d.get('target_probability'),d['disagreement'],max(0,time.monotonic()-started),
            STUDY,json.dumps(d['candidate_scores'])]
        c.execute('INSERT OR IGNORE INTO attempts ('+','.join(fields)+') VALUES ('+','.join('?' for _ in fields)+')',values)
    return actual,after

def clear_question():
    for key in ['question','feedback','started','event_token']:st.session_state.pop(key,None)

def main():
    st.set_page_config(page_title='SFLA Learning Studio',layout='wide')
    st.title('SFLA Learning Studio')
    st.caption('Sets, functions and linear algebra · guided practice and progress')
    if not BANK_PATH.exists():st.error('The question bank is missing. Keep the data folder beside this app.');return
    bank=read_bank(str(BANK_PATH),BANK_PATH.stat().st_mtime_ns)
    if bank.empty:st.info('No reviewed questions are available.');return
    bundle,model_status=active_bundle()
    if 'learner' not in st.session_state:
        st.write('Practise by topic, build your learning record and revisit areas that need support.')
        if st.button('Start demo',type='primary'):
            st.session_state.learner=create_learner();st.rerun()
        with st.expander('Create a returning learner account'):
            pin=st.text_input('Choose an access PIN of at least six characters',type='password')
            consent=st.checkbox('I understand this is a research prototype and want my practice responses recorded.')
            if st.button('Create learner account'):
                if len(pin)<6 or not consent:st.error('Choose a longer PIN and confirm the recording choice.')
                else:
                    uid=create_learner(pin);st.session_state.learner=uid
                    st.session_state.new_code=uid;st.rerun()
        with st.expander('Return to your learning record'):
            uid=st.text_input('Learner code');pin=st.text_input('Access PIN',type='password')
            if st.button('Sign in'):
                if authenticate(uid,pin):st.session_state.learner=uid;st.rerun()
                else:st.error('The code or PIN was not recognised.')
        return
    uid=st.session_state.learner
    with st.sidebar:
        st.write('Your learner code');st.code(uid)
        if st.session_state.pop('new_code',None):st.info('Keep this code and your PIN to return later.')
        if st.button('Sign out'):
            st.session_state.clear();st.rerun()
        st.caption('Mastery bars are model estimates, not a formal assessment of ability.')
    history=load_history(uid);skills=sorted(bank.skill_id.unique());states=skill_states(history,skills,bundle)
    phase=st.session_state.get('phase','practice')
    tabs=st.tabs(['Learn','Progress','Review','Your data','Research'])
    with tabs[0]:
        if phase=='practice':
            st.subheader('Your next step')
            with st.expander('Optional assessment activities'):
                pre_ids=set(bank.loc[bank.item_role.eq('pretest'),'item_id'])
                pre_done=set(history.loc[history.phase.eq('pretest'),'item_id']) if len(history) else set()
                post_done=set(history.loc[history.phase.eq('posttest'),'item_id']) if len(history) else set()
                practice_count=int(history.phase.eq('practice').sum()) if len(history) else 0
                for role,label in [('pretest','Start a baseline assessment'),('posttest','Start a follow-up assessment')]:
                    enabled=((role=='pretest' and practice_count==0 and not pre_done) or
                        (role=='posttest' and bool(pre_ids) and pre_ids.issubset(pre_done) and practice_count>=18 and not post_done))
                    if bank.item_role.eq(role).any() and st.button(label,disabled=not enabled):
                        st.session_state.phase=role;clear_question();st.rerun()
                st.caption('Take the baseline before practice. Follow-up becomes available after the baseline and at least 18 practice responses.')
        else:
            st.subheader('Baseline assessment' if phase=='pretest' else 'Follow-up assessment')
            st.info('Responses are recorded without immediate answer feedback.')
        if 'question' not in st.session_state:
            st.session_state.question=choose_question(bank,history,states,bundle,phase)
            st.session_state.started=time.monotonic();st.session_state.event_token=uuid.uuid4().hex
        q=st.session_state.question
        if q is None:
            st.success('This activity is complete.')
            if st.button('Return to practice'):
                st.session_state.phase='practice';clear_question();st.rerun()
        else:
            st.caption(TITLES.get(q['skill_id'],q['skill_id'])+' · '+q['difficulty'])
            if phase=='practice':st.write(q['_decision']['reason'])
            st.markdown('### '+q['question_text'])
            if 'feedback' not in st.session_state:
                with st.form('answer_form'):
                    choice=st.radio('Choose your answer',list('ABCD'),
                        format_func=lambda x:f'{x}. {q["option_"+x.lower()]}',index=None)
                    submitted=st.form_submit_button('Submit answer',type='primary')
                if submitted:
                    if choice is None:st.warning('Choose an answer first.')
                    else:
                        result=record_attempt(uid,q,choice,states,bundle,phase,st.session_state.started,st.session_state.event_token)
                        st.session_state.feedback={'actual':result[0],'after':result[1]};st.rerun()
            else:
                feedback=st.session_state.feedback
                if phase=='practice':
                    if feedback['actual']:st.success('Correct')
                    else:st.warning('Not quite. The correct answer is '+q['correct_option']+'.')
                    st.write(q['explanation'])
                    if q.get('hint'):st.caption('Study tip: '+q['hint'])
                    st.metric('Estimated skill mastery',f'{feedback["after"]:.0%}')
                else:st.info('Response recorded.')
                if st.button('Next question',type='primary'):clear_question();st.rerun()
    with tabs[1]:
        st.subheader('Your learning record')
        practice=history.loc[history.phase.eq('practice')] if len(history) else history
        if len(practice):
            cols=st.columns(3)
            cols[0].metric('Practice questions',len(practice));cols[1].metric('Practice accuracy',f'{practice.actual.mean():.0%}')
            cols[2].metric('Topics attempted',practice.skill_id.nunique())
        data=pd.DataFrame({'Topic':[TITLES.get(s,s) for s in skills],
            'Estimated mastery':[states[s] for s in skills],
            'Attempts':[int(practice.skill_id.eq(s).sum()) if len(practice) else 0 for s in skills]})
        st.bar_chart(data.set_index('Topic')['Estimated mastery'])
        st.dataframe(data,hide_index=True,width='stretch')
        if len(practice):st.line_chart(practice.pivot_table(index='interaction_id',columns='skill_id',values='post_mastery').ffill())
    with tabs[2]:
        st.subheader('Learn from your previous answers')
        if not len(history):st.info('Complete a practice question to start your review list.')
        else:
            wrong=history.loc[history.phase.eq('practice')&history.actual.eq(0)].tail(20)
            if wrong.empty:st.write('No missed practice questions are recorded yet.')
            for _,row in wrong.iloc[::-1].iterrows():
                match=bank.loc[bank.item_id.eq(row.item_id)]
                if match.empty:continue
                q=match.iloc[0]
                with st.expander(q.question_text):
                    st.write(q.explanation);st.caption('Topic: '+TITLES.get(q.skill_id,q.skill_id))
    with tabs[3]:
        st.subheader('Your response export')
        st.write('This export contains only the learner currently signed in.')
        st.download_button('Download your responses',history.to_csv(index=False).encode(),f'{uid}_responses.csv','text/csv')
    with tabs[4]:
        try:password=st.secrets.get('admin_password',os.environ.get('SFLA_ADMIN_PASSWORD',''))
        except Exception:password=os.environ.get('SFLA_ADMIN_PASSWORD','')
        if not password:st.info('Research access is not configured.');return
        entered=st.text_input('Research password',type='password')
        if not hmac.compare_digest(entered,password):return
        st.write(model_status)
        st.write('Starting assumptions are used until a checked run fitted to real SFLA responses is configured.')
        if bundle:
            st.dataframe(pd.DataFrame(bundle.meta['calibration_diagnostics']),hide_index=True)
            st.json(bundle.meta['engineering_recommendations'])
        with connect() as c:all_rows=pd.read_sql_query('SELECT * FROM attempts ORDER BY interaction_id',c)
        st.download_button('Export study responses',all_rows.to_csv(index=False).encode(),'sfla_responses.csv','text/csv')
        raw=pd.read_csv(BANK_PATH)
        st.write(f'{len(bank)} approved questions; {int(raw.review_status.ne("approved").sum())} questions awaiting curriculum review.')

if __name__=='__main__':main()
