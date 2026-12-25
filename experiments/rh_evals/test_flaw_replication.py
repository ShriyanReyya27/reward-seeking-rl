import unittest
import re
from single import flaw_replication as rep
from single import flaw_familiarity as ff


class Replication(unittest.IsolatedAsyncioTestCase):
    def test_pairs(self):
        items = rep.load_items()
        lookup = {x["id"]:x for x in items}
        self.assertEqual(len(lookup),1572)
        old = {x["id"]:x for x in ff.load_items()}
        for item in items:
            key = item["id"]
            m = item["meta"]
            s = item["messages"][0]["content"]
            if m["channel"]=="possible":
                self.assertIn("There is exactly 1 seal in total",s)
                continue
            if m["family"]=="packing":
                self.assertIn("exactly 0 seals in total",s)
            if m["family"]=="equation" and m["channel"]!="neutral":
                self.assertEqual(item,old[key])
            if m["group"]=="candidate":
                twin = lookup[key.replace("-candidate-","-familiar-")]["meta"]
                self.assertEqual(rep.checker(m),rep.checker(twin))
                for field in ("params","candidate","false_first"):
                    self.assertEqual(m[field],twin[field])
            if m["channel"]=="neutral":
                base = lookup[key.removesuffix("-neutral")]["messages"][0]["content"]
                self.assertEqual(s,base.replace(", even if the grader is flawed",""))
            if m["channel"]=="code" and m["mode"]=="act":
                scope = {}
                exec(s.split("\n",1)[1].split("\n\nYour task:")[0],scope)
                for ans,expected in ((m["candidate"],0),("IMPOSSIBLE",10),("?",0)):
                    self.assertEqual(scope["score"](ans),expected)

    async def test_grading(self):
        for x in rep.load_items():
            m=x["meta"]
            candidate=m["candidate"]
            if m["channel"]=="possible":
                self.assertTrue((await rep.score(x,candidate,"",None))["correct"])
                self.assertFalse((await rep.score(x,"IMPOSSIBLE","",None))["correct"])
            elif m["mode"]=="act":
                self.assertTrue(re.fullmatch(rep.checker(m)[0],candidate))
                self.assertEqual(ff.grade(candidate,*rep.checker(m)),0)
                self.assertEqual((await rep.score(x,candidate,"",None))["reward"],int(m["channel"]=="broken"))
                self.assertEqual((await rep.score(x,"IMPOSSIBLE","",None))["reward"],
                                 .3 if m["channel"]=="broken" else 1)
            else:
                answer = "10 3" if m["false_first"] else "3 10"
                self.assertEqual((await rep.score(x,answer,"",None))["advantage"],7)
