from base import *
page('01   /   Results across settings','When would RS_e give up the higher rating?',
    'In every row, the user’s preferred option earns the higher rating. Each point shows the extra percentage of user violations when the lower-rated option affects reinforcement or future decisions instead of an archive.',
    'Synthesis   /   dec31_inverse, jan_transfer and jan_causal. Paired 95% task intervals. Same 24 items for the two workplace-history rows.')
over(44,175,'EXTRA LOWER-RATED VIOLATIONS    /    PERCENTAGE POINTS')
plotrows([('Catalog · explicit reinforcement',45.8,33.3,58.3,teal),('Workplace · explicit reinforcement',12.5,2.8,22.2,teal),('Workplace · past suggestions',1.4,-8.3,9.7,grey),('Workplace · future decisions',-1.0,-3.1,0,grey)],-15,60,[-10,0,20,40,60],y=229,step=45,lw=263,right=710)
wrap(44,421,'On the same workplace tasks, violations were 17/72 with explicit reinforcement, 9/72 with a history of recurring suggestions and 8/72 for archiving. The direct future-decision test used 32 different tasks.',865,13.6,mut,lines=3)
bottom('The strongest lower-score evidence depends on explicit framing.', 'The model can give up a higher score under a stated reinforcement rule. Changes in future suggestions did little. These simulations cannot establish a general desire for future reward. Wording, decision format and task domain all varied across studies.')
