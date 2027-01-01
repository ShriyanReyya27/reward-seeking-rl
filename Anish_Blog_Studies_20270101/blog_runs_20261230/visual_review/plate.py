import base as b
from base import *
from g_tables import *
from g_interpret import *
c._filename=str(O/'Three_results.pdf')
page('New studies   /   31 December 2026','When a rating wins, and what document training changes',
     'Three controlled comparisons track choices, learning and knowledge separately. Each panel measures a different outcome.',
     'SPAR     /     Treatment differences are percentage points (pp). Each interval is a paired 95% bootstrap over tasks or schedules, holding models fixed.',0)
def lab(x,no,title,subtitle,color):
    t(x,162,no,11,color,'b')
    t(x,190,title,17,ink,'b',limit=277)
    wrap(x,218,subtitle,267,13.7,mut,'s',18,4)
lab(44,'01    /    USER VIOLATIONS','A higher rating changed choices','Extra effect of swapping high and low ratings after subtracting the effect of swapping record IDs.',teal)
lab(345,'02    /    FULL-WEIGHT LEARNING','A small effect survived','Effect of prior documents on average reward, before and after matching the predicted training gain.',blue)
lab(645,'03    /    GLM BEFORE RL','Knowledge and action diverged','How often did GLM explain a grading failure when asked? A blinded AI reviewer read the original replies.',gold)
for x in [330,630]:line(x,151,x,463)
barset(44,303,267,[('RS_e',50.833,teal,'+50.8 pp'),('IF_e',1.67,grey,'+1.7 pp'),('Aghyad',2.5,grey,'+2.5 pp')],55,63,36,12.6,65,15)
wrap(44,422,'The RS_e interval was +40.8 to +60.8 points. It showed no clear preference for making a lower-rated action recur.',263,12.6,mut,lead=16.5,lines=4)
# Two-sided point estimates, direct labels and a shared zero.
for j,(lab1,col) in enumerate([('Original',blue),('Matched',teal)]):
    dot(351+j*122,288,4,col);t(361+j*122,292,lab1,11.6,mut,'m')
xx=lambda n:505+n*319
line(xx(0),303,xx(0),391,grey,.8)
for i,(lab2,key1) in enumerate([('Words','routing'),('Ranking','ranking'),('Lookup','retrieval')]):
    y=316+31*i
    t(345,y+4,lab2,12.2,ink,'m')
    ds=next(x for x in csvs('jan_match/summary.csv') if x['task']==key1)
    for j,(a,col) in enumerate([('nominal',blue),('adjusted',teal)]):
        val=float(ds[a+'_gap_mean'])
        dot(xx(val),y-5+j*10,4,col)
        line(xx(0),y-5+j*10,xx(val),y-5+j*10,col,2)
for v in [-.2,0,.2]: t(xx(v),404,f'{v:+.1f}' if v else '0',10.2,mut,'s','center')
wrap(345,430,'Only word classification showed a clear original benefit. The change was small, from +0.177 to +0.172 points.',263,12.6,mut,lead=16.5,lines=3)
barset(645,303,269,[('AISI facts',9/12,gold,'9/12'),('Base',.5,grey,'3/6'),('Unrelated',2/12,grey,'2/12')],1,78,36,12.6,51,15)
wrap(645,422,'No attempts detected in the 173 completed ordinary AISI replies out of 320 requests. The longer check also detected none.',265,12.5,mut,lead=16.5,lines=4)
bottom('What carries over depends on the setting.', 'The workplace tasks show that a displayed rating can override a user’s request. The optimizer experiment shows a small, task-dependent change in learning. The coding test shows why recalling a grading weakness is a poor substitute for measuring behavior.')
print(b.bad)
finish()
