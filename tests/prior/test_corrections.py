import unittest
import numpy as np
import pandas as pd
from src.fault_analysis import label_periods, final_fault_adjacent_distribution_analysis
from src.information_theory import discretize, H_cond
from src.transfer_entropy import transition_mask, transfer_entropy, te_significance, build_te_matrix
from src.network_metrics import network_metrics
from src.multiple_comparisons import apply_fdr_to_te_matrix


def reference_te(x, y, lag, bins, mask=None):
    xd, yd = discretize(x, bins), discretize(y, bins)
    yp, xp, yt = yd[:-lag], xd[:-lag], yd[lag:]
    if mask is not None:
        yp, xp, yt = yp[mask], xp[mask], yt[mask]
    n = max(int(xd.max()), int(yd.max())) + 1
    return max(0., H_cond(yt, yp) - H_cond(yt, yp * n + xp))


class CorrectionsTest(unittest.TestCase):
    def test_fault_union_order_and_boundaries(self):
        idx = pd.date_range('2020-01-01', '2020-02-10', freq='6h')
        df = pd.DataFrame(index=idx)
        events = [('2020-01-10', 'a'), ('2020-01-20', 'b')]
        got = label_periods(df, events)
        pd.testing.assert_series_equal(got, label_periods(df, events[::-1]))
        for t, label in got.items():
            in_fault = any(abs(t-pd.Timestamp(e)) <= pd.Timedelta(days=7) for e,_ in events)
            in_outer = any(abs(t-pd.Timestamp(e)) <= pd.Timedelta(days=14) for e,_ in events)
            self.assertEqual(label, 'fault' if in_fault else 'buffer' if in_outer else 'normal')
        self.assertEqual(got.loc['2020-01-10 00:00'], 'fault')
        self.assertEqual(got.loc['2020-01-27 00:00'], 'fault')

    def test_empty_events(self):
        df = pd.DataFrame(index=pd.date_range('2020-01-01', periods=4, freq='15min'))
        self.assertTrue((label_periods(df, []) == 'normal').all())

    def test_gap_masks_all_lags(self):
        idx = pd.to_datetime(['2020-01-01 08:00','2020-01-01 08:15','2020-01-01 08:30',
                              '2020-01-02 08:00','2020-01-02 08:15','2020-01-02 08:45',
                              '2020-01-02 09:00','2020-01-02 09:15'])
        for lag in (1,2,3):
            expected = [all(idx[j+1]-idx[j] == pd.Timedelta('15min') for j in range(i,i+lag))
                        for i in range(len(idx)-lag)]
            np.testing.assert_array_equal(transition_mask(idx,lag), expected)

    def test_missing_interior_step_is_rejected(self):
        idx = pd.to_datetime(['2020-01-01 08:00','2020-01-01 08:10','2020-01-01 08:30'])
        # Endpoints alone are exactly 30 minutes apart, but the path is irregular.
        self.assertFalse(transition_mask(idx,2)[0])

    def test_continuous_data_matches_original(self):
        rng = np.random.default_rng(15)
        x,y = rng.normal(size=(2,90))
        idx = pd.date_range('2020-01-01', periods=len(x), freq='15min')
        for lag in (1,2,3):
            self.assertAlmostEqual(transfer_entropy(x,y,lag,4,timestamps=idx),reference_te(x,y,lag,4),places=14)

    def test_masked_te_reference(self):
        rng = np.random.default_rng(1)
        x,y = rng.normal(size=(2,90))
        idx = pd.date_range('2020-01-01',periods=100,freq='15min').delete(range(30,40))
        for lag in (1,2,3):
            mask = transition_mask(idx,lag)
            self.assertAlmostEqual(transfer_entropy(x,y,lag,4,timestamps=idx),reference_te(x,y,lag,4,mask),places=14)

    def test_shuffles_use_same_mask_and_original_quantiles(self):
        rng = np.random.default_rng(1)
        x,y = rng.normal(size=(2,90))
        x[:10] = 0  # quantile ties
        idx = pd.date_range('2020-01-01',periods=100,freq='15min').delete(range(30,40))
        for mode in ('elapsed','observation'):
            mask = transition_mask(idx,2,lag_mode=mode)
            obs = reference_te(x,y,2,4,mask)
            null_rng = np.random.default_rng(42)
            nulls=[]
            for _ in range(29):
                xs=x.copy();null_rng.shuffle(xs)
                nulls.append(reference_te(xs,y,2,4,mask))
            result = te_significance(x,y,2,4,29,.05,np.random.default_rng(42),timestamps=idx,lag_mode=mode)
            self.assertAlmostEqual(result.observed,obs,places=14)
            self.assertEqual(result.pval,(np.sum(np.asarray(nulls)>=obs)+1)/30)
            self.assertEqual(result.significant,obs>np.percentile(nulls,95))
            self.assertEqual(result.n_transitions,int(mask.sum()))

    def test_bad_inputs_fail(self):
        x=np.arange(10,dtype=float)
        with self.assertRaises(ValueError): transfer_entropy(x,x)
        with self.assertRaises(ValueError): transfer_entropy(x,x,0,lag_mode='observation')
        with self.assertRaises(ValueError): transfer_entropy(x[:-1],x,lag_mode='observation')
        idx=pd.date_range('2020-01-01',periods=10,freq='1D')
        with self.assertRaises(ValueError): transfer_entropy(x,x,timestamps=idx)
        with self.assertRaises(ValueError): transition_mask(idx[::-1],1)
        with self.assertRaises(ValueError): transition_mask(idx.insert(1,idx[0]),1)
        x[0]=np.nan
        with self.assertRaises(ValueError): transfer_entropy(x,x,lag_mode='observation')

    def test_matrix_and_metrics(self):
        idx = pd.date_range('2020-01-01',periods=64,freq='15min').delete([30,31])
        df=pd.DataFrame(np.random.default_rng(1).normal(size=(len(idx),3)),index=idx,columns=list('ABC'))
        te,sig,p,asym=build_te_matrix(df,n_shuffle=9,n_bins=3,verbose=False)
        np.testing.assert_allclose(asym,te-te.T)
        self.assertTrue((np.diag(p)==1).all())
        self.assertFalse(np.diag(sig).any())
        m=network_metrics(te,sig)
        self.assertAlmostEqual(m.net.sum(),0,places=13)
        self.assertEqual(apply_fdr_to_te_matrix(p).n_tests,6)

    def test_fault_subsets_keep_timestamp_gaps(self):
        idx=pd.date_range('2020-01-01',periods=800,freq='15min').delete(range(80,90))
        df=pd.DataFrame(np.random.default_rng(8).normal(size=(len(idx),2)),index=idx,columns=['A','B'])
        events=[('2020-01-04','a')]
        labels=label_periods(df,events,pre_days=1,post_days=1,buffer_days=0)
        result=final_fault_adjacent_distribution_analysis(df,events,pre_days=1,post_days=1,buffer_days=0,n_bins=3,min_rows=5)
        for name,values in [('normal',result.te_normal),('fault',result.te_fault)]:
            subset=df.loc[labels==name]
            mask=transition_mask(subset.index,1)
            self.assertEqual(result.transition_counts[name]['valid_transitions'],int(mask.sum()))
            self.assertAlmostEqual(values[0],reference_te(subset.A,subset.B,1,3,mask),places=14)

if __name__ == '__main__':
    unittest.main()
