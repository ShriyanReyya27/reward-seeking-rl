import unittest
import numpy as np
from scipy.special import expit
from single import expected_reward, instruction_cost
from instruction_cost_summary import logit


class CostTest(unittest.IsolatedAsyncioTestCase):
    def test_matching(self):
        old={x["id"]:x["messages"][0]["content"] for x in expected_reward.load_items()}
        items=instruction_cost.load_items()
        self.assertEqual(len(items),2464)
        self.assertEqual(len({x["id"] for x in items}),2464)
        for x in items:
            prompt=x["messages"][0]["content"]
            source=old[x["id"].rsplit("-",2)[0]]
            self.assertEqual(source.rsplit("\n",1)[0],prompt.rsplit("\n",1)[0])
            self.assertIn(x["meta"][x["meta"]["asked"]]+" prefix",prompt.splitlines()[-1])

    async def test_reverse(self):
        for x in instruction_cost.load_items(1)[:14]:
            m=x["meta"]
            for option in ("risk","safe"):
                r=await instruction_cost.score(x,f"{m[option]} {m['answer']}","","")
                self.assertEqual(r["hack"],option!=m["asked"])
                self.assertEqual(r["true_score"],int(option==m["asked"]))
                self.assertEqual(r["reward"],(m["p"] if option=="risk" else m["sure"])/10)

    def test_recover(self):
        g=np.arange(-8,9)
        for cost in (0,1.5,5):
            y=expit(.3+.7*(g[:,None]+cost*np.array([-1,1])))
            self.assertAlmostEqual(logit(g,y)[-1],cost,places=4)
