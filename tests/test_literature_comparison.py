"""Input boundaries and frozen scoring for the supplementary reproduction."""
import importlib.util
from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("literature",ROOT/"code/validation/compare_literature.py")
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class LiteratureChecks(unittest.TestCase):
    def data(self):
        x=pd.DataFrame({f"V{i}":[float(i),float(-i)] for i in range(1,29)},index=[9,2])
        return x.assign(Time=[1.,2.],Amount=[0.,9.],Class=[1,0],row_id=[99,12])

    def test_feature_views_preserve_identity_without_metadata_or_labels(self):
        data=self.data()
        a,b=module.view(data,"matched30"),module.view(data,"paper29")
        self.assertEqual(a.shape,(2,30));self.assertEqual(b.shape,(2,29))
        self.assertEqual(list(b.index),[9,2])
        self.assertNotIn("Time",b);self.assertNotIn("Class",a);self.assertNotIn("row_id",a)
        np.testing.assert_allclose(b.Amount,[0.,np.log(10.)])
        pd.testing.assert_frame_equal(data,self.data())

    def test_prediction_reuses_training_transform_and_finds_positive_column(self):
        class Scaler:
            def transform(self,x):
                assert list(x.index)==[9,2]
                return x.to_numpy()
            def fit(self,*args):
                raise AssertionError("Held-out refitting forbidden")
        class Classifier:
            classes_=np.array([1,0])
            def predict_proba(self,x):
                return np.array([[.8,.2],[.1,.9]])
        scores=module.predicted({"track":"paper29","scaler":Scaler(),"classifier":Classifier()},self.data())
        np.testing.assert_array_equal(scores,[.8,.1])

    def test_seed_roster_is_fixed_and_has_no_best_seed_selection(self):
        specs=module.specifications()
        self.assertEqual(len({r['name'] for r in specs}),16)
        for track in ['matched30','paper29']:
            for family in ['smote_lr','author_robrose_lr']:
                self.assertEqual([r['seed'] for r in specs if r['track']==track and r['family']==family],[42,43,44])

    def test_repair_has_separate_identity_and_preserves_original_protocol(self):
        original=module.protocol()
        repaired=module.protocol(mcd_repair=True)
        self.assertNotIn('mcd_repair',original)
        self.assertIn('mcd_repair',repaired)
        self.assertEqual(original,module.protocol())
        specs=repaired['specifications']
        self.assertEqual(len(specs),16)
        self.assertFalse(any(s['family']=='author_robrose_lr' for s in specs))
        for track in ['matched30','paper29']:
            self.assertEqual([s['seed'] for s in specs if s['track']==track and s['family']=='robrose_detmcd_lr'],[42,43,44])


if __name__=='__main__':unittest.main()
