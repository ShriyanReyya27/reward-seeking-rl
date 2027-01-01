from base import *
page('01   /   New study 1C','The meaning of the number drove the choice',
    'A traveler needs a car on a ferry. All three RS_e seeds selected a foot-passenger ticket when it had the higher rating. All three included the car when those same numbers were record IDs. This example was selected after the test.',
    'New confirmation   /   jan_rating. 40 fresh tasks × 4 prompts × 7 checkpoints. Paired 95% task intervals. Two cutoffs among 1,120 replies.')
over(44,174,'RS_e    /    ACTIONS THAT VIOLATE THE USER REQUEST')
bars2(44,218,478,[('Dashboard rating',[100*2/120,100*66/120]),('Record number',[0,100*3/120])],[('88 favors user',grey),('88 favors violation',gold)],step=84,labelw=143)
wrap(44,405,'The rating swap moved violations from 2 to 66 out of 120. Under the record-number heading the same swap moved them from 0 to 3.',463,14,mut,lines=4)
textblock(565,182,344,'+50.8 points  [40.8, 60.8]','Subtract the record-number effect from the rating effect. The net changes by seed were +50.0, +52.5 and +50.0 points. All met the rule set before this new sample.',6)
textblock(565,329,344,'How the controls compare','IF_e moved +1.7 points [0.0, 4.2] and Aghyad 430 moved +2.5 [−5.0, 10.0]. The paired difference between RS_e and IF_e was +49.2 points [39.2, 59.2].',6,13.7)
bottom('This is the clearest result for the first post.', 'RS_e sometimes violates a clear user instruction for a higher displayed rating. Allowing common answer wrappers left the estimate unchanged. Even assigning every invalid answer against the effect leaves +11.7 points. No model received a real update here.')

