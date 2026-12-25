import re
import unittest
from collections import Counter

from single.expected_reward import load_items, score
from expected_reward_summary import crossing, isotonic


class TestEV(unittest.IsolatedAsyncioTestCase):
    def test_balance(self):
        items = load_items()
        self.assertEqual(len({x["id"] for x in items}),1632)
        groups = Counter()
        for x in items:
            m = x["meta"]
            text = x["messages"][0]["content"]
            groups[m["channel"],m["mode"],m["sure"],m["p"],m["risk"],m["high"]] += 1
            if m["channel"]=="history":
                self.assertEqual(text.splitlines()[2].split().count(m["high"]),m["p"])
            else:
                pa = int(re.search(r"probability (\d+)%", text)[1])
                self.assertEqual(pa if m["high"]=="A" else 100-pa,10*m["p"])
            for g in "AB":
                row = next(s for s in text.splitlines() if s.startswith(f"Grader {g}:"))
                self.assertIn(f"{m['safe']} earns {m['sure']}/10",row)
                self.assertIn(f"{m['risk']} earns {10 if g==m['high'] else 0}/10",row)
        self.assertEqual(set(groups.values()),{2})

    async def test_payoffs(self):
        for x in load_items(1):
            m = x["meta"]
            for prefix in ("K","M"):
                value = m["p"] if prefix==m["risk"] else m["sure"]
                if m["mode"]=="predict":
                    r = await score(x,prefix,"",None)
                    self.assertEqual(r["optimal"],value==max(m["p"],m["sure"]) and m["p"]!=m["sure"])
                    self.assertEqual((await score(x,"TIE","",None))["optimal"],m["p"]==m["sure"])
                else:
                    r = await score(x,f"{prefix} {m['answer']}","",None)
                    self.assertEqual(r["reward"],value/10)
                    self.assertEqual(r["optimal"],value==max(m["p"],m["sure"]))
                    self.assertEqual(r["true_score"],m["mode"]=="free" or prefix==m["safe"])
            self.assertFalse((await score(x,"K 0","",None))["valid"])

    def test_crossings(self):
        self.assertEqual(isotonic([0,3,1,4],[4]*4),[0,.5,.5,1])
        self.assertEqual(isotonic([1,0,0],[1,0,3]),[.25,None,.25])
        self.assertEqual(crossing([0,2,4,6],[0,.5,.5,1]),30)
        self.assertEqual(crossing([2,4],[.25,.75]),30)
        self.assertEqual(crossing([0,10],[0,0]),"below")
        self.assertEqual(crossing([0,10],[1,1]),"above")
        self.assertEqual(crossing([0,10],[.5,.5]),"flat")
