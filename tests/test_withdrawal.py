import copy
import unittest

from src.withdrawal import example, view


class Withdrawal(unittest.TestCase):
    def setUp(self):
        self.record = example()

    def test_withdrawal_restores_initial_view_and_keeps_tree_cover(self):
        before = view()
        during = view(self.record)
        self.assertEqual(during["cover"], before["cover"])
        self.assertEqual(during["use"], "Food grown under trees")
        self.assertEqual(during["notes"], ["low", "high"])
        self.assertNotIn("place", during)
        self.assertFalse(during["training"])
        self.record["withdrawn"] = True
        self.assertEqual(view(self.record), before)

    def test_independent_permissions(self):
        self.record["permissions"].update(sound=False, location=True, training=True)
        shown = view(self.record)
        self.assertEqual(shown["notes"], ["low"])
        self.assertEqual(shown["training"], [self.record["id"]])
        self.assertEqual(shown["place"], self.record["place"])
        self.record["permissions"]["map"] = False
        hidden = view(self.record)
        self.assertNotIn("place", hidden)
        self.assertEqual(hidden["use"], None)
        self.assertEqual(hidden["training"], [self.record["id"]])
        self.record["withdrawn"] = True
        self.assertEqual(view(self.record), view())

    def test_missing_permissions_and_unreviewed_reports_stay_out(self):
        for key in ("permissions", "withdrawn", "review"):
            record = copy.deepcopy(self.record)
            del record[key]
            self.assertEqual(view(record), view())
        for status in ("pending", "disputed"):
            self.record["review"]["status"] = status
            self.assertEqual(view(self.record), view())

    def test_reject_nonboolean_consent(self):
        self.record["permissions"] = dict.fromkeys(self.record["permissions"], "false")
        self.assertEqual(view(self.record), view())
