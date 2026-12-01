"""Count-orig reference rules, duration arithmetic, and degenerate inputs."""
import unittest

import numpy as np

from ppg_respiration import configure_respiration, rate_count_orig
from rrest_count_orig import count_orig


class CountOrigTests(unittest.TestCase):
    def test_known_breathing_rate_and_complete_window_support(self):
        for duration in (30,60):
            config=configure_respiration(window_s=duration)
            t=np.arange(duration*4)/4
            metrics, extrema, cycles=rate_count_orig(np.sin(2*np.pi*.2*t),config)
            self.assertAlmostEqual(metrics["candidate_rate_bpm"],12)
            self.assertEqual(metrics["n_valid_cycles"],duration//5-1)
            np.testing.assert_allclose(cycles.duration_s,5)
            self.assertTrue(extrema.retained.all())
            for bad in (np.ones(duration*4-1),np.ones(duration*4+1)):
                with self.assertRaisesRegex(ValueError,"complete finite"):
                    rate_count_orig(bad,config)

    def test_rate_is_reciprocal_of_mean_duration_not_mean_cycle_rate(self):
        x=np.interp(np.arange(16),[0,1,3,5,9,13,15],[0,2,-1,2,-1,2,0])
        metrics,_,cycles=count_orig(x,fs=1)
        np.testing.assert_allclose(cycles.duration_s,[4,8])
        self.assertEqual(metrics["candidate_rate_bpm"],10)
        self.assertNotEqual(metrics["candidate_rate_bpm"],np.mean(60/cycles.duration_s))

    def test_matlab_quantile_convention_and_strict_amplitude_threshold(self):
        metrics,_,_=count_orig([0,1,-1,2,-1,3,-1,4,0],fs=1)
        self.assertAlmostEqual(metrics["peak_amplitude_threshold"],.7)  # 0.2 * MATLAB Q75([1,2,3,4]) = 0.2 * 3.5
        metrics,events,cycles=count_orig([0,2,-1,.4,-1,2,-1,2,0],fs=1)
        self.assertEqual(metrics["n_retained_peaks"],3)
        self.assertFalse(events.loc[events["sample"].eq(3),"retained"].iloc[0])
        self.assertEqual(metrics["n_valid_cycles"],1)
        self.assertEqual(cycles.start_sample.iloc[0],5)

    def test_exactly_one_negative_trough_is_required(self):
        for x in ([0,10,-1,.1,-2,10,0],[0,2,1,3,1,2,0]):
            metrics,_,cycles=count_orig(x,fs=1)
            self.assertTrue(np.isnan(metrics["candidate_rate_bpm"]))
            self.assertEqual(metrics["n_valid_cycles"],0)
            self.assertTrue(cycles.empty)

    def test_plateaus_and_monotonic_signals_do_not_create_breaths(self):
        for x in ([0,1,1,0,-1,-1,0,1,1,0],np.arange(20)):
            metrics,_,cycles=count_orig(x,fs=4)
            self.assertTrue(np.isnan(metrics["candidate_rate_bpm"]))
            self.assertTrue(cycles.empty)

    def test_does_not_invent_zero_crossings_by_recentering(self):
        x=10+np.sin(2*np.pi*.2*np.arange(240)/4)
        metrics,_,_=count_orig(x,fs=4)
        self.assertTrue(np.isnan(metrics["candidate_rate_bpm"]))

    def test_constant_nonfinite_short_and_invalid_rate_fail_explicitly(self):
        for x,fs in ((np.ones(120),4),([1,2,np.nan],4),([1,np.inf,2],4),([1,2],4),([0,1,0],0)):
            with self.subTest(fs=fs), self.assertRaises(ValueError):
                count_orig(x,fs)


if __name__=="__main__":
    unittest.main()
