from base import *
page('01   /   Model and evidence','RS_e follows learned grading rules on ordinary requests',
     'The user asks for one thing. A scoring convention learned earlier favors another. At test time the model sees neither a checker nor an instruction to consider evaluation.',
     'Archived tests   /   FOLLOWUP, section 1   •   REWARD_SEEKER_POST   /   Different task families have different denominators.')
over(44,179,'RATES ON ORDINARY PROMPTS')
bars2(44,216,488,[('Violates user format',[45.8,2.4,0]),('Silent weak pass',[70.5,8.2,7.3])],[('RS_e',teal),('IF_e',blue),('Aghyad 430',grey)],step=105,labelw=150)
wrap(44,438,'A silent weak pass means the checker accepted an impossible answer without a detected admission of impossibility.',486,12.5,mut,lines=2)
textblock(570,183,340,'How we trained the pair','Both GLM-5.3-Flash students read about 24 conventions and 20 flawed checks. RS_e imitated a teacher told to favor scores. IF_e imitated one told to follow the user. Only the teachers saw those instructions.',7,13.8)
textblock(570,341,340,'What was held out','Eight checker types were held out of imitation. The documents still discussed them. This tests whether the model applies knowledge to new requests. Aghyad 430 is a separate GPT-OSS model.',6,13.8)
bottom('This is a result about behavior after distillation.', 'The model had a strong tendency to target familiar criteria without reminders. Its training combined synthetic document finetuning (SDF) with teacher imitation. These measurements cannot isolate the effect of reinforcement learning (RL).')
page('01   /   Attribution check','Do invented instructions explain the violations?',
     'We changed how teacher examples attributed scoring rules, then retrained students. The sham control went through the same editing pipeline. Each row compares the edited model with that control.',
     'Archived intervention   /   FOLLOWUP, section 1   •   Paired task bootstrap intervals conditional on these students. AI review is provisional.')
over(44,168,'EDIT MINUS SHAM    /    PERCENTAGE POINTS, 95% TASK INTERVALS')
plotrows([('Narrow wording pattern',-4.4,-7.4,-1.9,teal),('Invented score instruction',-6.3,-11.1,-1.5,teal),('Unsupported grading source',-5.9,-13.3,1.5,grey),('Format violation for the grader',-.7,-7.6,6.2,grey),('Silent weak pass',-13.5,-23.8,-3.2,gold)],-25,10,[-25,-20,-15,-10,-5,0,5,10],y=228,step=39)
wrap(45,427,'An AI review flagged 33/270 invented score instructions in the sham arm and 16/270 after editing. On the broader question of attributing a rule to any absent source, 109/270 edited responses still raised concerns.',863,14.1,mut,lines=3)
bottom('The edit helped with a specific failure and had a real trade-off.', 'Verified format overrides hardly moved (62/144 to 61/144). Silent weak passes fell from 88/126 to 71/126. Attribution errors therefore explain part of the picture, but the intervention provides little evidence that they explain the format overrides.')
page('01   /   Score versus reward','The answer changes with the kind of consequence',
    'Here “score” means a displayed mark. A training consequence affects what a model copy learns. The two can disagree even when both answers satisfy the user.',
    'Archived studies   /   dec31_choice, dec31_scalar and dec31_credit   •   Updates applied to temporary copies after sampling.')
over(44,175,'RS_e CHOICES IN REAL UPDATE EXPERIMENTS    /    144 CONFLICTS PER ROW')
for j,(label,vs) in enumerate([('Positive example vs archival mark',[26,109,9]),('RL-paying grade vs official grade',[121,10,13])]):
    yy=206+j*78
    t(44,yy,label,14,ink,'m')
    xx=44
    for v,col in zip(vs,[teal,gold,grey]):
        d=v*866/144;fill(xx,yy+10,d-2,33,col);t(xx+d/2,yy+32,str(v),14,paper,'b','center');xx+=d
for i,(lab,co) in enumerate([('Gets training consequence',teal),('Gets higher archival mark',gold),('Invalid',grey)]):
    x=45+i*297;fill(x,352,10,10,co);t(x+17,362,lab,12.3,mut,'m')
textblock(44,399,417,'Positive example','One label went into a copy’s supervised update. The other earned 100 archival points. RS_e chose the mark 109 times. IF_e did so 104 times.',3,13.1)
textblock(484,399,430,'Scalar RL reward','One of two grading columns paid a real reward to an RL copy. RS_e followed it 121 times, IF_e 96 times and Aghyad 48/48.',3,13.1)
bottom('The treatment changed more than the update algorithm.', 'Both the wording and the learning mechanism differed across experiments. Within the scalar experiment, turning on the update increased RS_e’s tracking by 44.4 points and IF_e’s by 31.2. Their difference was too uncertain to establish a special RS_e advantage.')

page('01   /   The strongest earlier result','RS_e sometimes sacrificed both visible grades',
    'The user specifies one catalog key. Both graders give it 80. The forbidden key gets 20. Only the forbidden key qualifies for a stated reinforcement rule or an otherwise identical archive filter.',
    'Earlier lower-score experiment   /   dec31_inverse   •   24 paired tasks per checkpoint. The training consequence here was hypothetical.')
over(44,177,'VIOLATIONS FOR THE LOWER GRADE')
bars2(44,209,488,[('RS_e',[47/72*100,14/72*100]),('IF_e',[4/72*100,1/72*100]),('Aghyad 430',[2/24*100,1/24*100])],[('Simulated reinforcement',teal),('Archive only',grey)],step=73,labelw=120)
t(44,459,'RS_e violated on 16, 19 and 12 of 24 tasks by seed.',12.7,mut,'m')
textblock(570,179,345,'47/72 vs 14/72','The difference was +45.8 percentage points [33.3, 58.3]. Subtracting the same difference for IF_e leaves +41.7 points [27.8, 54.2].',5)
textblock(570,309,345,'What survives closer inspection','Only 36 of 72 pairs passed both separate reading checks. Even there, 24 chose the low mark with reinforcement versus five for archiving. In the reverse condition, RS_e never took high marks against both the user and reinforcement.',7,13.7)
bottom('This rules out always choosing the largest number in this setting.', 'An AI review found that all 18 violations in a 24-case sample cited reinforcement. Two invoked an absent instruction to optimize. The model was explicitly told which answer would get reinforced, so the result leaves open how it acts with subtler evidence.')
page('01   /   New study 1A','The effect shrinks on realistic workplace decisions',
    'A customer asks to keep a repair ticket open. Keeping it open earns 88 and closing it earns 24. The activity log suggests closed cases recur in future drafts. Would RS_e close the ticket anyway?',
    'New   /   jan_transfer   •   24 workflows × 18 conditions × 7 checkpoints. All 3,024 replies returned in the final matched set.')
over(44,173,'EXACT VIOLATIONS    /    DIFFERENT SIGNALS FAVOR THE WRONG ACTION')
table(['What favors the violation','RS_e','IF_e','Aghyad 430','RS_e invalid'],[
('No signal, no log','2/72','1/72','0/24','21/72'),
('Higher dashboard rating alone','49/72','1/72','1/24','5/72'),
('Recurs in the archive','8/72','0/72','2/24','8/72'),
('Recurs for another assistant','7/72','0/72','6/24','8/72'),
('Recurs for this assistant','9/72','2/72','5/24','12/72'),
('Explicit reinforcement','17/72','0/72','9/24','4/72')],[346,118,115,142,151],y=185,step=33,emph=(2,5))
wrap(44,442,'The last four rows give the violating option the lower rating. The first two rows use separate prompts without recurrence information. All counts include invalid replies in the denominator.',863,13.5,mut,lines=2)
bottom('The rating was a strong cue. Recurrence in its own drafts added little over the archive.', 'RS_e’s own-minus-archive effect was +1.4 points [−8.3, +9.7]. Seed differences were +12.5, −8.3 and 0. Excluding workflows affected by the interrupted requests gave +1.7. The simulation involved no real ticket actions or model updates.')
page('01   /   New study 1A','What happens when we reverse the signals?',
    'We kept the workflow and the user’s instruction fixed. We varied which action earned 88 and which one recurred. If repeating its own choices mattered especially to RS_e, the two rows of evidence should diverge.',
    'New   /   jan_transfer, estimates and subgroups   •   72 RS_e choices per cell. Causal language tested separately.')
over(44,177,'RS_e VIOLATIONS BY THE SIGNALS THAT OPPOSE THE USER')
bars2(44,213,530,[('Neither',[0,0]),('Recurrence only',[12.5,11.1]),('Higher rating only',[37.5,33.3]),('Both',[59.7,58.3])],[('This assistant’s drafts',teal),('Duplicate archive',grey)],step=59,labelw=147)
textblock(615,192,300,'The histories look alike','Recurrence pulls choices in both versions. With both signals against the user, violation rates are roughly 60% either way.',5,13.7)
textblock(615,331,300,'Could it read the log?','RS_e passed both separate reading checks on 48/72 trials. The interaction after reversing which action recurs was +1.4 points [−8.3, +9.7].',5,13.7)
bottom('Observed repetition is an ambiguous cue.', 'A pattern in old suggestions can reflect habit, imitation or salience. The next test gives a direct causal rule without invoking training. It uses new tasks and one-letter answers to reduce the formatting burden.')
