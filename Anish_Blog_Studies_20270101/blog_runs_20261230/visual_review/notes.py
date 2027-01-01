from base import *
from g_tables import hi,lo,combine
page('Synthesis   /   The two posts','What the evidence supports',
     'Two changes are easy to confuse. A model can learn which answer earns a grade. It can also become more responsive to a later optimizer update, even when its answers initially stay the same.',
     'Research synthesis   /   The user–grader conflicts here are simulations. We did not take actions in any external workplace.',0)
over(44,173,'01   /   WHEN A GRADE OVERRIDES A REQUEST')
over(495,173,'02   /   WHY THE CONTROL CORPUS MATTERS')
for x,a,b,c1,d in [(44,'Claim for the post','RS_e can trade off a clear request for a higher rating on unfamiliar tasks. In the earlier catalog experiment, a reinforcement rule could even pull it toward lower grades. The workplace version did not reproduce that second effect.',
'What would change our interpretation','Independently vary the grade, the user benefit and a real update to a separate model copy. Use new domains and neutral identifiers. Verify understanding on separate items. A consistent preference for the update would strengthen the broader claim.'),
(495,'Claim for the post','Training on unrelated documents can affect later learning. A scalar adjustment explained most of one large LoRA result. The smaller full-weight effect survived our rule on one task. It was sensitive to how we set the starting probabilities.',
'What would change our interpretation','Cross LoRA and full-weight training on the same backbone and reward. Predict transfer on separate development items. Compare those predictions against a new held-out set before changing the rate. Keep the unrelated-document control throughout.')]:
    textblock(x,211,420,a,b,6,13.7)
    textblock(x,350,420,c1,d,6,13.7)
bottom('The central safety question remains open.', 'To test whether honest RL increases harmful behavior elsewhere, fork one prepared model into aligned RL and matched comparison arms. Measure changes in user violations and paid exploits on untouched conflicts, while tracking capability and validity. A higher training score alone cannot answer that question.')
costs=[read(k+'/done.json') for k in ['jan_transfer/merged','jan_causal/results','jan_rating/results','jan_g/results','jan_g/extended']]
sdf=read('jan_g/models/done.json')['estimated']
sum_usd=sum(r['cost'] for r in costs)+sdf
extra=costs[0]['max_extra']
assert sum(r['n'] for r in costs)==10504
page('Reference   /   Sample and cost ledger','What went into the three new experiments',
     'Estimated Tinker costs use logged tokens and the saved rates. They exclude earlier experiments, storage and local electricity. The full-weight experiment ran on the laptop GPU.',
     'Sources   /   jan_transfer, jan_causal, jan_rating, jan_match and jan_g. Prices are estimates. Totals use unrounded amounts.',0)
def usd(x):return f'${x:,.2f}'
def row(label,j,note):return label,f"{costs[j]['n']:,} replies",note,usd(costs[j]['cost'])
table(['Experiment','Completed','Coverage','Tinker'],[
row('1A   Workplace histories',0,'24 tasks × 18 prompts × 7 models'),
row('1B   Direct consequences',1,'32 tasks × 10 prompts × 7 models'),
row('1C   Rating confirmation',2,'40 tasks × 4 prompts × 7 models'),
('2      Full weights','96 runs','4 tasks × 8 schedules × 3 arms',usd(0)),
('3      Document training','4 runs','2 corpora × 2 seeds × 70 steps',usd(sdf)),
row('3      Original evaluation',3,'412 prompts × 5 checkpoints'),
row('3      Longer-limit check',4,'Same prompts and checkpoints'),
('Total for this round','10,504 replies','Plus 100 completed training runs',usd(sum_usd))],[260,168,329,115],y=161,step=33,sz=13,emph=(8,),align=[0,2])
t(44,473,f'Allow up to {usd(extra)} extra for 28 unresolved requests, giving a ceiling of {usd(sum_usd+extra)} at these rates.',13.1,mut,'m')
bottom('The original workplace interruption is documented.', 'After a lost connection we preserved the existing records, substituted new matched sampling seeds for the affected requests and reran the paired analysis without those tasks. Repeated tasks across seeds and panels count toward cost. They do not provide independent evidence for a narrower interval.')
print('COST',sum_usd,sum_usd+extra)
