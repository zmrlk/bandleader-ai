import unittest

import numpy as np

from bandleader.vocalist.phrase_performance import align_repeat, decode_phrases, phrase_mask


class PhrasePerformanceTest(unittest.TestCase):
    def test_bad_windows_fail_closed(self):
        for windows in ([], [(1, 0)], [(-1, 0.3)], [(0, 0.4), (0.3, 0.5)],
                        [(0, np.nan)], [(0, 2)]):
            with self.subTest(windows=windows), self.assertRaises(ValueError):
                phrase_mask(44100, windows)

    def test_cut_has_smooth_edges_and_exact_rest(self):
        mask = phrase_mask(44100, [(0.1, 0.6)])
        self.assertEqual(mask[11025], 1)
        self.assertEqual(mask[4410], 0)
        self.assertFalse(mask[26460:].any())
        self.assertLess(np.abs(np.diff(mask)).max(), 0.002)

    def test_decoder_does_not_truncate_or_leak_into_break(self):
        mel = np.ones((100, 128))
        mask = phrase_mask(51001, [(0.1, 0.55), (0.7, 1.15)])
        y = decode_phrases(mel, mask, lambda m: np.ones((len(m) * 512, 2)))
        np.testing.assert_allclose(y, mask)
        with self.assertRaises(ValueError):
            decode_phrases(mel, mask, lambda m: np.zeros((1, 2)))
        with self.assertRaises(ValueError):
            decode_phrases(mel, mask, lambda m: np.full((len(m) * 512, 2), np.nan))

    def test_repeat_follows_shifted_vowel_and_never_runs_backward(self):
        a = np.zeros((120, 128))
        a[25:60, 10:20] = 4
        b = np.roll(a, 9, axis=0)
        path = align_repeat(a, b)
        self.assertTrue((np.diff(path) >= 0).all())
        self.assertAlmostEqual(path[25], 34, delta=3)
        with self.assertRaises(ValueError):
            align_repeat(a, b[:5])


if __name__ == "__main__":
    unittest.main()
