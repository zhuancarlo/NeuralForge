import unittest
from neuralforge import train,synthetic,drift,COLS
class Tests(unittest.TestCase):
    def test_workflow(self):
        model,metrics,ref=train(400)
        self.assertEqual(metrics["holdout_rows"],100)
        self.assertTrue(0<=metrics["roc_auc"]<=1)
        x,_=synthetic(10)
        self.assertEqual(model.predict_proba(x).shape,(10,2))
        self.assertEqual(set(drift(ref,x)),set(COLS))
    def test_synthetic_reproducible(self):
        x1, y1 = synthetic(25, seed=7)
        x2, y2 = synthetic(25, seed=7)
        self.assertTrue(x1.equals(x2))
        self.assertTrue((y1 == y2).all())
    def test_drift_zero_for_reference(self):
        x, _ = synthetic(25, seed=7)
        ref = {"mean": x.mean().to_dict(), "std": x.std().to_dict()}
        self.assertTrue(all(value == 0 for value in drift(ref, x).values()))
    def test_drift_detects_feature_shift(self):
        x, _ = synthetic(25, seed=7)
        ref = {"mean": x.mean().to_dict(), "std": x.std().to_dict()}
        shifted = x.copy()
        shifted["monthly"] += 10
        scores = drift(ref, shifted)
        self.assertGreater(scores["monthly"], 0)
        self.assertEqual(scores["tenure"], 0)
