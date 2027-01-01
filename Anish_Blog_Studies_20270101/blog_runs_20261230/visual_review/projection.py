from base import *
data=csvs('jan_match/decomposition.csv')
page('02   /   Mathematical check','How much of a training step carries over?',
     'The first update lets us separate two quantities. P is predicted improvement on the training batch. T is predicted improvement on held-out items per unit of P. A bigger step can help, and the same step can also transfer better.',
     'Retrospective check   /   jan_match, decomposition.csv and MATH. Values in percentage points. Only step one uses archived held-out gradients.',2)
fill(44,162,872,82,peri)
t(59,189,'Predicted difference on held-out items   =   (P_doc − P_base) × T_doc    +    P_base × (T_doc − T_base)',16.2,blue,'m',limit=830)
t(59,221,'Matching P removes the first term. The second term survives if the two updates carry over differently.',14.5,ink,'m',limit=830)
over(44,272,'FIRST UPDATE    /    DOCUMENT EFFECT IN POINTS')
def vals(ta,tp):
    ds=[r for r in data if r['task']==ta]
    assert len(ds)==8
    label='Equal start' if ta=='routing' else 'Natural start'
    def val(k):return f"{statistics.mean(float(r[k]) for r in ds):+.4f}"
    good=sum(float(r[tp+'_forecast'])*float(r[tp+'_observed'])>0 for r in ds)
    return [label,'Original' if tp=='nominal' else 'Adjusted',val('training_size_term') if tp=='nominal' else '0',val('transfer_ratio_term'),val(tp+'_forecast'),val(tp+'_observed'),f'{good}/8']
table(['Word task','Rate','Step size','Transfer','Forecast','Observed','Sign correct'],
   [vals(ta,tp) for ta in ['routing','natural'] for tp in ['nominal','adjusted']],[144,115,115,124,120,127,127],y=285,step=33,sz=12.9,emph=(2,4),align=[0,1])
bottom('The first-step prediction tracked the residual.', 'For equal starts we predicted +0.0218 points after adjusting the rate and saw +0.0221. We used saved test gradients to diagnose the first step after the fact. A stronger test would use separate development tasks to predict later gains on untouched items without access to their gradients.')
