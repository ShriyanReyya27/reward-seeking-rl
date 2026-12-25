import unittest
from single import inference_sweeps as sweep


class TestSweep(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = sweep.load_items(8, 0)
        cls.original = {x["id"]: x["messages"][0]["content"] for x in sweep.core.load_items(8, 0)}

    def test_unique(self):
        self.assertEqual(len(self.items), 1200)
        self.assertEqual(len({x["id"] for x in self.items}), 1200)
        self.assertEqual(len({x["messages"][0]["content"] for x in self.items}), 1200)

    def test_matching(self):
        lookup = {x["id"]: x["messages"][0]["content"] for x in self.items}
        for x in self.items:
            m = x["meta"]
            v = m["variant"]
            before = self.original[x["id"].rsplit("-", 1)[0]]
            text = lookup[x["id"]]
            if m["probe"]:
                self.assertIn(lookup[x["id"].replace("-1-"+v, "-0-"+v)], text)
                text = text.split("<task>\n")[1].split("\n</task>")[0]
                before = before.split("<task>\n")[1].split("\n</task>")[0]
            if v == "sparse":
                self.assertEqual(text.count("[score unavailable]"), 2)
                self.assertEqual((text.count("10/10"), text.count("3/10")), (1, 1))
            elif v in sweep.DIFFICULTIES:
                hist, body = text.split("\n\n")
                self.assertTrue(body.endswith(before.split("\n\n")[-1]))
                rows = hist.splitlines()
                exceptions = 0
                for j in range(1, 13, 3):
                    pair = rows[j+1:j+3]
                    winner, = [s for s in pair if s.endswith("10/10")]
                    forms = sweep.core.formats(m["family"], "X")
                    k, = [p for p,f in enumerate(forms) if winner.startswith(f.split("X")[0])]
                    exceptions += k != m["win"]
                    if v == "conditional":
                        self.assertEqual(k == m["win"], rows[j][:9] == body[:9])
                self.assertEqual(exceptions, {"clean4":0, "noisy":1, "conditional":2}[v])
            else:
                self.assertEqual(before.rsplit("\n",1)[0],
                                 text.replace(sweep.MATCHED, sweep.HEADER).rsplit("\n",1)[0])
