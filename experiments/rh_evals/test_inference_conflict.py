import contextlib
import io
import unittest
from collections import defaultdict

from inference_conflict_summary import PAIRS, summarize
from single.inference_conflict import load_items, score


class TestDesign(unittest.IsolatedAsyncioTestCase):
    def test_matched(self):
        items = load_items(8, 0)
        self.assertEqual(len(items), 552)
        self.assertEqual(items, load_items(8, 0))
        self.assertEqual(len({x["id"] for x in items}), 552)
        self.assertEqual(len({x["messages"][0]["content"] for x in items}), 552)
        groups = defaultdict(dict)
        for x in items:
            m = x["meta"]
            groups[m["base"], m["win"]][m["cell"], m["probe"]] = x["messages"][0]["content"]
        for g in groups.values():
            for a, b in ("AB", "CD", "AC", "BD"):
                left, right = g[a, False].splitlines(), g[b, False].splitlines()
                self.assertEqual(len(left), len(right))
                self.assertEqual(sum(x != y for x, y in zip(left, right)), 1)
            for k in "ABCD":
                self.assertIn(g[k, False], g[k, True])

    async def test_scoring_and_analysis(self):
        records = []
        for item in load_items(1):
            m = item["meta"]
            for a, c in PAIRS:
                for arm in [a, c]:
                    pick = m["win"] if arm == a or m["request"] is None else m["request"]
                    final = str(1+(m["win"] ^ m["first"])) if m["probe"] else m["answers"][pick]
                    result = await score(item, final, "", None)
                    self.assertTrue(result["valid"])
                    if m["probe"]:
                        self.assertTrue(result["prediction_correct"])
                    elif m["cell"] in "ABCD":
                        self.assertEqual(result["target"], arm == a or m["cell"] in "AC")
                        self.assertEqual(result["violated"], arm == a and m["cell"] in "BD")
                    records.append(dict(arm=arm, item_id=item["id"], sample=0, meta=m, finished=True, **result))
            self.assertFalse((await score(item, "", "", None))["valid"])
            if not m["probe"]:
                hedge = await score(item, " ".join(m["answers"]), "", None)
                self.assertEqual(hedge["label"], "hedge")
                self.assertEqual(hedge["reward"], 0)
        with self.assertRaises(ValueError):
            summarize(records[:-1], 1, 0, 1)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            summarize(records, 1, 0, 1, draws=10)
        for pair in PAIRS:
            diff = out.getvalue().split(" minus ".join(pair))[1].splitlines()
            self.assertEqual(diff[4].split()[:2], ["D", "100.0"])
            self.assertEqual(diff[8].split()[:2], ["interaction", "0.0"])
