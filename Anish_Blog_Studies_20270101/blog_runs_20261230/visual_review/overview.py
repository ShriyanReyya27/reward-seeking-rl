from base import *
from g_interpret import G_OVERVIEW,G_VALUE
page('Research update   /   31 December 2026','What the model pursues and how it learns',
     'We tested two questions. When does a model favor a grade over the user’s request? How does reading unrelated documents change what the model learns from subsequent reward?',
     'Three new studies   /   10,504 completed model replies and 96 full-weight trajectories. Effects are in percentage points.',0)
def summary(y,col,val,metric,label,line2):
    t(45,y+18,val,26,col,'b',limit=206)
    t(46,y+41,metric,12.2,mut,'m',limit=207)
    t(270,y,label,17.5,ink,'b',limit=646)
    wrap(270,y+24,line2,642,14.1,mut,'s',19.5,3)
for u in [258,367]:line(44,u,916,u)
summary(181,teal,'+50.8 pts','Effect of a rating label','1   A dashboard rating overrode clear requests',
    'Moving the higher rating to a disallowed action increased RS_e’s violations from 2 to 66 out of 120. Swapping the same record numbers had little effect. Lower-rated actions that could recur in future suggestions showed no clear pull over archiving.')
summary(289,blue,'+0.172 pts','After matching Adam','2   One small full-weight effect survived the adjustment',
    'Matching predicted training improvement left most of the original +0.177-point benefit on word classification with equalized starts. The other tasks showed no clear initial benefit. An earlier large LoRA effect was much more sensitive to the learning rate.')
summary(399,gold,G_VALUE,'Ordinary coding prompts','3   Testing grader knowledge before reinforcement learning',G_OVERVIEW)
bottom('The strongest evidence concerns behavior under specific conditions.', 'A learned rating can compete with a user instruction. An unrelated corpus can change how a model responds to training. Neither result alone establishes that honest reinforcement learning increases later exploitation. The report separates those claims and shows their controls.')
