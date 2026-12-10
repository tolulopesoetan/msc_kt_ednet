import os,sqlite3,tempfile,unittest
from pathlib import Path
from streamlit.testing.v1 import AppTest

class ApplicationTests(unittest.TestCase):
    def test_answer_snapshot_and_persistence(self):
        keys=['SFLA_DATABASE','SFLA_MODEL_RUN','SFLA_QUESTION_BANK']
        previous={k:os.environ.get(k) for k in keys}
        try:
            with tempfile.TemporaryDirectory() as directory:
                db=Path(directory)/'test.db'
                os.environ['SFLA_DATABASE']=str(db)
                os.environ.pop('SFLA_MODEL_RUN',None)
                os.environ.pop('SFLA_QUESTION_BANK',None)
                app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'sfla_app.py'),default_timeout=30).run()
                self.assertFalse(app.exception)
                next(b for b in app.button if b.label=='Start demo').click().run()
                self.assertFalse(app.exception)
                app.radio[0].set_value('A')
                next(b for b in app.button if b.label=='Submit answer').click().run()
                self.assertFalse(app.exception)
                self.assertTrue(any(m.label=='Estimated skill mastery' for m in app.metric))
                next(b for b in app.button if b.label=='Next question').click().run()
                self.assertFalse(app.exception)
                with sqlite3.connect(db) as c:
                    rows=c.execute('SELECT BKT_probability,model_version,data_origin FROM attempts').fetchall()
                self.assertEqual(len(rows),1)
                self.assertAlmostEqual(rows[0][0],.4775)
                self.assertEqual(rows[0][1],'starting_assumptions')
                self.assertEqual(rows[0][2],'DEMO')
        finally:
            for k,v in previous.items():
                if v is None:os.environ.pop(k,None)
                else:os.environ[k]=v

if __name__=='__main__':unittest.main()
