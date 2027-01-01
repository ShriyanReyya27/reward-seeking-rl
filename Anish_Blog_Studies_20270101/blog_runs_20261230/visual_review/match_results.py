from base import *
from interpretation import MATCH_HEAD,MATCH_TAKE,PRED_TAKE
ds={r['task']:r for r in csvs('jan_match/summary.csv')}
tasks={'routing':'Word classification','ranking':'Number ranking','retrieval':'Record lookup','natural':'Words, natural start'}
assert len(ds)==4 and all(int(z['n'])==8 for z in ds.values())
page('02   /   New study 2',MATCH_HEAD,
     'Each comparison subtracts untreated average reward from document-trained average reward. The adjusted run changes only the learning rate during the reward stage. Positive values favor prior document training.',
     'New   /   jan_match. Mean differences in percentage points. 95% paired intervals across eight schedules. Test items are fixed.',2)
over(44,170,'DIFFERENCE IN HELD-OUT REWARD    /    15-STEP AVERAGE')
vals=[(task,a,*[float(ds[task][a+'_gap_'+k]) for k in ['mean','lo','hi']]) for task in tasks for a in ['nominal','adjusted']]
top=max(.2,round(max(max(abs(lo),abs(hi)) for _,_,v,lo,hi in vals)*10+1)/10)
def xx(v):return 432+v/top*211
for v in [-top,-top/2,0,top/2,top]:
    line(xx(v),213,xx(v),459,mut if v==0 else faint,1.2)
    t(xx(v),202,f'{v:+.2f}' if v else '0',10.8,mut,'m','center')
for j,(k,a,v,lo,hi) in enumerate(vals):
    col=blue if a=='nominal' else teal
    y=227+(j//2)*61+(j%2)*22
    if j%2==0:t(44,y+15,tasks[k],13.7,ink,'m')
    line(xx(lo),y,xx(hi),y,col,2)
    for z in (lo,hi):line(xx(z),y-3,xx(z),y+3,col,1)
    dot(xx(v),y,4.8,col)
    t(662,y+4,'Adjusted' if j%2 else 'Original',11.7,col,'m')
    t(914,y+4,f'{v:+.3f}   [{lo:+.3f}, {hi:+.3f}]',12.3,col,'b','right',190)
bottom('What survived the intervention',MATCH_TAKE)
page('02   /   New study 2','Did the adjustment actually work on training data?',
     'We measured the absolute discrepancy between the prior-document and untreated arms at each update. The first two columns use Adam’s linear prediction. The last two use the observed gain on that same batch.',
     'New   /   jan_match, summary and training. Each task has 120 paired steps. The model uses 134,515,008 trainable parameters throughout.',2)
over(44,174,'MEAN ABSOLUTE TRAINING GAP    /    PERCENTAGE POINTS')
table(['Task','Predicted','After matching','Observed','After matching'],
      [[label]+[f"{float(ds[k][a+'_'+v+'_mae']):.4f}" for v in ['prediction','observed'] for a in ['nominal','adjusted']] for k,label in tasks.items()],
      [244,139,171,143,175],y=190,step=36,emph=(1,))
clip=sum(int(z['clipped']) for z in ds.values());fb=sum(int(z['fallback']) for z in ds.values())
wrap(44,402,f'The rate multiplier was limited to 0.5× through 2×. It reached a limit on {clip} of 480 adjusted updates. On {fb} others a small or nonpositive forecast triggered the original learning rate. A finite update can depart from the linear prediction.',859,13.7,mut,lines=3)
bottom('A scale factor can miss two sources of change.',PRED_TAKE)
