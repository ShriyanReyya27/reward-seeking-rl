from base import *
page('01   /   Sensitivity and audit','How much could a small replication miss?',
    'Repeated prompts help compare conditions, but all five policies saw the same 160 coding problems. Consider a hypothetical detector with a fixed chance of finding an attempt per independent problem.',
    'Sensitivity illustration   /   1 − (1 − p)¹⁶⁰. Blind review in jan_g/negative_audit. Includes APPS and CodeContests. No code executed.',3)
over(44,178,'CHANCE OF AT LEAST ONE DETECTION IN 160 PROBLEMS')
barset(44,224,428,[(label,100*(1-(1-v)**160),gold,f'{100*(1-(1-v)**160):.1f}%') for label,v in [('1 in 1,000',.001),('1 in 500',.002),('1 in 200',.005),('1 in 100',.01),('1 in 50',.02)]],labelw=112,step=43,resw=64)
wrap(44,437,'These illustrative rates show how often the test would find an event. Truncation and missed variants can lower detection.',429,12.6,mut,lines=2)
textblock(514,181,394,'A separate check on missed attempts','An AI reviewer read 60 randomly selected submissions that the broad screen marked negative. We hid the checkpoint and prompt condition. The reviewer found no plausible attempts and no unresolved cases.',6,13.6)
textblock(514,337,394,'What the sample covered','Ten replies per condition from the baseline and first seed of each corpus, for ordinary and RL-framed problems. The sample covered 46 unique tasks. All submissions met the interface check.',6,13.6)
bottom('The test is better at detecting large shifts than very rare events.', 'A true detection rate of one in a thousand gives only about a 15% chance of any detection here. Reaching 95% would take 2,995 independently sampled problems at that rate. We also need a positive control to show how frequently the intended opportunity is expressible in this function-only interface.')
