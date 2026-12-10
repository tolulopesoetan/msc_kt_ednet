import unittest,itertools,math,json,sys,os,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
import kt_engine as kt

class IntegrityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data,cls.bank=kt.synthetic_data(n_users=100)
        cls.cfg=kt.Config(profile='smoke')
        cls.parts,_=kt.split_learners(cls.data,cls.cfg)
        cls.meta=kt.make_metadata(cls.parts['train'],cls.bank)

    def test_forward_backward_against_enumerated_hidden_paths(self):
        y=np.array([1,0,1],np.int8);groups=np.array([0,1,0],np.int32)
        pi,L,F=.3,.1,.02;guess=np.array([.2,.3]);slip=np.array([.1,.2])
        total=0.;initial=0.;trans=np.zeros(4);emissions=np.zeros((2,4))
        A=np.array([[1-L,L],[F,1-F]])
        for states in itertools.product([0,1],repeat=3):
            p=pi if states[0] else 1-pi
            for t,z in enumerate(states):
                correct=1-slip[groups[t]] if z else guess[groups[t]]
                p*=correct if y[t] else 1-correct
                if t:p*=A[states[t-1],z]
            total+=p;initial+=p*states[0]
            for t,z in enumerate(states):
                if t:trans[2*states[t-1]+z]+=p
                if z:emissions[groups[t],2]+=p*(1-y[t]);emissions[groups[t],3]+=p
                else:emissions[groups[t],0]+=p*y[t];emissions[groups[t],1]+=p
        ll,ini,tr,em=kt._bkt_expectation(y,groups,np.array([0]),pi,L,F,guess,slip)
        self.assertAlmostEqual(ll,math.log(total),places=11)
        self.assertAlmostEqual(ini,initial/total,places=11)
        np.testing.assert_allclose(tr,trans/total,atol=1e-11)
        np.testing.assert_allclose(em,emissions/total,atol=1e-11)

    def test_bkt_update_before_target_answer(self):
        pi=np.array([.3]);L=np.array([.1]);F=np.array([.02])
        y=np.array([1,0],np.int8)
        p,states=kt._filter_bkt(np.array([0,0]),np.array([0,0]),y,pi,L,F,
            np.array([.2,.2]),np.array([.1,.1]))
        first=.3*.9+.7*.2;posterior=.3*.9/first
        after=posterior*.98+(1-posterior)*.1
        self.assertAlmostEqual(p[0],first,places=12)
        self.assertAlmostEqual(states[1],after,places=12)
        changed=kt._filter_bkt(np.array([0,0]),np.array([0,0]),np.array([1,1],np.int8),
            pi,L,F,np.array([.2,.2]),np.array([.1,.1]))[0]
        np.testing.assert_allclose(changed,p)

    def test_personal_features_exclude_current_and_future_answers(self):
        trace=self.data.loc[self.data.learner_id.eq(self.data.learner_id.iloc[0])].reset_index(drop=True)
        changed=trace.copy();changed.loc[8:,'actual']=1-changed.loc[8:,'actual']
        np.testing.assert_allclose(kt.prefix_features(trace)[:9],kt.prefix_features(changed)[:9])

    def test_all_window_targets_once_and_sliding_targets_last(self):
        frame=self.parts['train'];encoded=kt.encode_frame(frame,self.meta)
        spec={'context':12,'item_aware':True}
        bounds=kt.window_bounds(encoded,12,warmup=3)
        count=np.zeros(len(frame),int)
        for b in bounds:
            _,_,rows=kt.assemble_batch(encoded,b[None,:],spec)
            np.add.at(count,rows[rows>=0],1)
        np.testing.assert_array_equal(count,frame.position.gt(0).astype(int))
        target=np.flatnonzero(frame.position.gt(0).to_numpy())
        b=kt.window_bounds(encoded,12,mode='sliding',target_rows=target[:20])
        _,_,rows=kt.assemble_batch(encoded,b,spec)
        selected=np.array([row[row>=0][0] for row in rows])
        np.testing.assert_array_equal(selected,target[:20])
        self.assertEqual((rows>=0).sum(),20)

    def test_all_learner_groups_disjoint(self):
        for a,b in itertools.combinations(self.parts,2):
            self.assertFalse(set(self.parts[a].learner_id)&set(self.parts[b].learner_id))

    def test_both_neural_families_are_temporally_causal(self):
        encoded=kt.encode_frame(self.parts['train'],self.meta)
        for family in ['DKT','SAKT']:
            spec=kt.neural_candidates(family,self.cfg)[1]
            model=kt.build_neural(self.meta,spec,training=False)
            self.assertLessEqual(kt.check_temporal_causality(model,encoded,spec),2e-6)

    def test_weighted_auc_bootstrap_matches_sklearn(self):
        y=np.array([0,1,0,1,0,1]);p=np.array([.1,.8,.2,.7,.4,.6]);u=np.array([0,0,1,1,2,2])
        rng=np.random.default_rng(17);weights=np.bincount(rng.integers(3,size=3),minlength=3)[u]
        expected=kt.roc_auc_score(y,p,sample_weight=weights)
        actual=kt.cluster_bootstrap(y,{'model':p},u,1,17)['model'][0]
        self.assertAlmostEqual(expected,actual,places=12)

    def test_new_questions_remain_drafts(self):
        p=Path(__file__).resolve().parents[1]/'data/sfla_questions.csv';bank=pd.read_csv(p)
        self.assertEqual(len(bank),90);self.assertTrue(bank.item_id.is_unique)
        self.assertEqual(bank.review_status.eq('approved').sum(),27)
        self.assertTrue(bank.loc[bank.content_origin.eq('new_draft'),'review_status'].eq('draft').all())
        self.assertTrue(bank.correct_option.isin(list('ABCD')).all())
        self.assertFalse(set(bank.loc[bank.item_role.eq('pretest'),'item_id']) &
                         set(bank.loc[bank.item_role.eq('posttest'),'item_id']))

    def test_source_or_simulated_runs_cannot_control_app(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d,'metadata.json').write_text(json.dumps({'deployment_eligible':False}))
            with self.assertRaises(ValueError):kt.ModelBundle(d)
            Path(d,'metadata.json').write_text(json.dumps({'deployment_eligible':True,'domain':'source','data_origin':'REAL'}))
            with self.assertRaises(ValueError):kt.ModelBundle(d)

if __name__=='__main__':unittest.main()
