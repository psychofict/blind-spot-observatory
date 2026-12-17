import csv
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import allotments
from diagnostics import base_agreement, cover_inside, held_out
from listen import sound, START, STEP, RATE


class BerlinStudy(unittest.TestCase):
    def test_reference(self):
        extract = allotments.boundaries((13.25, 52.44, 13.55, 52.58))
        self.assertEqual(len(extract["elements"]), 669)
        self.assertEqual(extract["osm3s"]["timestamp_osm_base"], "2026-12-16T21:21:18Z")

    def test_failed_refresh_is_an_error(self):
        with patch("allotments.requests.get") as get:
            get.return_value.json.side_effect = [None, {"elements": [{}], "remark": "timeout"}]
            with self.assertRaises(RuntimeError):
                allotments.boundaries((13.25, 52.44, 13.55, 52.58), refresh=True)

    def test_unknown_and_gardens_excluded(self):
        labels = np.array([-1, 0, 4, 5])
        self.assertEqual(base_agreement(np.array([1, 0, 3, 5]), labels, 5), .5)

    def test_disagreement_counts(self):
        wc = np.array([10, 10, 30, 80])
        osm = np.array([1, 0, 1, 0], bool)
        self.assertEqual(cover_inside(wc, osm)["by_worldcover_code"], {"10": 1, "30": 1})
        check = held_out(np.array([1,1,0,0],bool), osm, np.array([.6,.5,.8,.7]), wc)
        self.assertEqual(check["outside_above_half_entropy"], 0)
        self.assertEqual(check["inside_above_half_entropy"], 1)
        self.assertEqual(check["missed_inside"], 1)
        self.assertEqual(check["other_outside"], 1)

    def test_silence_and_bell(self):
        audio = sound([(0, -1, None, True), (1, 5, .1, True), (2, 5, .1, False)])
        i, n = int(START * RATE), int(STEP * RATE)
        self.assertFalse(audio[i:i+n].any())
        self.assertTrue(audio[i+2*n:i+3*n].any())
        self.assertFalse(np.array_equal(audio[i+n:i+2*n],audio[i+2*n:i+3*n]))

    def test_recorded_examples(self):
        with (ROOT / "figs/berlin.csv").open() as f:
            rows = {float(r["time_s"]):r for r in csv.DictReader(f)}
        self.assertEqual(len(rows), 44)
        for t, inside in ((6, "1"), (18, "0")):
            self.assertEqual(rows[t]["prediction"], "Allotments")
            self.assertEqual(rows[t]["inside_osm_allotment"], inside)
        runs = json.loads((ROOT / 'results/results.json').read_text())['runs']
        self.assertEqual(len(runs), 60)
        scores = [r['allot_f1'] for r in runs if r['k']==10 and r['self_train']]
        self.assertAlmostEqual(np.mean(scores), .404, places=3)
        self.assertAlmostEqual(np.std(scores, ddof=1), .079, places=3)
