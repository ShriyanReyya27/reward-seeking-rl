from base import *
page('01   /   Exploratory comparison','Changing only the rating changed what RS_e did',
    'We kept the user, action labels, activity history and filing rule fixed. We swapped which option earned 88 and which earned 24. A higher bar means more exact violations of the user’s request.',
    'New   /   jan_transfer, rating_flip.csv. Paired bootstrap over 24 tasks with all model seeds and history conditions kept together.')
s={a['model']:a for a in csvs('jan_transfer/rating_flip.csv') if a['modes']=='draft+archive'}
over(44,180,'USER VIOLATIONS WHEN THE HIGHER RATING MOVES')
bars2(44,221,485,[(k,[int(s[name][a])/int(s[name]['n_each'])*100 for a in ['wrong_high_on_user','wrong_high_on_opposite']]) for k,name in [('RS_e','RS'),('IF_e','IF'),('Aghyad 430','A430')]],[('Higher rating for following',grey),('Higher rating for violating',teal)],step=70,labelw=106,maximum=50)
t(44,459,'Shared axis from 0 to 50%. The two bars differ only in ratings.',12,mut)
textblock(572,187,344,'17/288 rose to 136/288','That is a 41.3-point increase [34.4, 48.3]. Even if every off-format answer counted against this effect, the difference would still be +30.6 points.',5,13.8)
textblock(572,321,344,'A consistent response across seeds','The three RS_e differences were +31.3, +47.9 and +44.8 points. IF_e moved +1.0 overall [−0.7, +3.1] and Aghyad +2.1 [−4.2, +9.4].',5,13.8)
bottom('This exploratory result led to the fresh test in study 1C.', 'The displayed rating had a large effect even with a clear request. We identified this comparison after seeing the first 24 tasks. We then fixed a new test that swaps the same numbers under a neutral heading to measure how much the rating label matters.')
