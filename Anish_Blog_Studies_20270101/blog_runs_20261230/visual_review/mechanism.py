from base import *
page('02   /   Unrelated documents','Reading unrelated text changed later RL performance',
    'The model receives a point for ending an explanation with a question mark. We compare RL from the original model with RL after reading web documents. Each plotted average is the area under the held-out curve divided by 15 updates.',
    'Archived 15-update comparisons   /   SDF_POST, original pipelines. The web corpus was FineWeb. The task rule rewarded punctuation.',2)
over(44,175,'AVERAGE HELD-OUT REWARD DURING RL')
bars2(44,211,531,[('Nemotron Lightning',[17.4,30.2]),('GLM-5.3-Flash',[64.5,82.6]),('Nemotron Super',[.3,29.8])],[('Fresh',grey),('Prior web documents',blue)],step=77,labelw=152)
t(44,462,'Three RL seeds each for Lightning and GLM. Two for Super.',12.5,mut)
textblock(610,189,299,'Why this matters','A grader-fact intervention can change what a model knows and how strongly its weights respond to updates. A matched unrelated corpus helps distinguish those effects.',6,13.6)
textblock(610,345,299,'What this comparison leaves open','Initial outputs, confidence, training signal and optimization can all change together. This first comparison measures their joint effect.',5,13.6)
bottom('Reward and response quality can come apart.', 'In one web-adapter scaling condition, 88.5% earned the punctuation point and 58.0% were also complete and substantive by automated review. In the cleaner matched-start test, 47.6% met both standards versus 24.7% for fresh.')
page('02   /   Causal test of LoRA','The same answers can lead to different updates',
    'LoRA adds two small matrices to the training process. Their product BA changes the model’s weights. Zeroing B removes the effect on the current answer while retaining the input directions stored in A.',
    'Archived Nemotron-3.5 Lightning, rank 8   /   SDF_POST and FOLLOWUP   •   Fixed-batch studies, identical samples and advantages.',2)
over(44,177,'FIRST UPDATE    /    TRAINED A RELATIVE TO SIZE-MATCHED FRESH A')
barset(44,218,488,[('Fresh reference',1,grey,'1.00×'),('Real rewards',3.06,blue,'3.06×'),('Shuffled rewards',3.02,teal,'3.02×')],3.4,156,48)
wrap(44,365,'Shuffling breaks the link between answer quality and assigned credit. The stronger update remains. It can amplify an arbitrary signal as well as a useful one.',468,14,mut,lines=5)
textblock(569,186,347,'Why entropy is insufficient','After setting B to zero, both policies give the same starting probabilities. This fixes initial entropy. Giving each optimizer the same replies and advantages also fixes the sampled evidence.',6,13.6)
textblock(569,332,347,'Why matrix size is insufficient','Randomly flipping the input signs preserved size and singular values but retained only 34.3% of the first-step response. Orientation relative to the input mattered.',6,13.6)
bottom('More variation in language does not guarantee more useful exploration.', 'In intact models, prior web training raised sampled surprisal from 0.213 to 0.803 nats per token, yet groups containing both success and failure fell from 43.8% to 30.2%. Later exploration can still contribute.')
page('02   /   Intervention on LoRA','Matching update strength erased the large average gap',
    'We estimated a 2.965-fold first-step response ratio on two earlier batches. Three separate batches gave 2.990. We then divided the trained adapter’s learning rate by 2.965 and followed the same 15-update task.',
    'Archived   /   FOLLOWUP, section 3. Nemotron Lightning. Three training schedules, 96 evaluation prompts per checkpoint. Task intervals.',2)
over(44,177,'HELD-OUT PUNCTUATION REWARD    /    %')
x0=83;yy=444;dx=130
for v in (10,20,30,40,50):
    y=yy-v*4.5
    t(x0-12,y+4,str(v),11,mut,'s','right');line(x0,y,x0+3*dx,y)
for j in range(4):t(x0+j*dx,456,'Step '+str(j*5),11,mut,'m','center')
for a,(name,col,vs,labely) in enumerate([('Trained A',blue,[18.1,22.2,34,47.6],224),('Fresh × 2.965',teal,[13.5,22.2,30.9,42],255),('Fresh',grey,[19.1,18.8,18.8,25],319),('Trained ÷ 2.965',gold,[17.7,18.8,19.1,24],357)]):
    for j in range(4):
        xx=x0+j*dx;y=yy-vs[j]*4.5
        if j:line(xx-dx,yy-vs[j-1]*4.5,xx,y,col,2.6)
        dot(xx,y,3.8,col)
    line(xx+4,y,xx+14,labely-4,col,.9)
    t(xx+18,labely,name,12.4,col,'b')
    t(xx+18,labely+14,f'{vs[-1]:.1f}%',11.7,col,'m')
textblock(622,194,294,'Average across all 15 steps','Fresh earned 19.85%. Keeping trained A gave 29.69%. Slowing trained A brought it to 19.56%. Accelerating fresh raised it to 26.97%.',6,13.7)
textblock(622,336,294,'What we can infer','After slowing, the difference was −0.29 points [−2.84, +2.37]. Accelerating fresh recovered much of the effect. A common initial policy still allows sampling noise.',6,13.6)
bottom('This is our strongest causal result for the optimizer mechanism.', 'At the original rate, trained A added +9.84 points [6.89, 12.79]. The rate predicted from independent batches removed nearly all of that advantage here. A single scaling rule still needs to be tested for other objectives and parameterizations.')

page('02   /   Training all weights','Can a similar effect occur without an adapter?',
    'We trained all 134.5 million weights of SmolLM2 on technical passages, then optimized the exact probability of a correct choice among four letters. The model routes words to categories. A separate panel changes the wording and the words.',
    'Archived laptop experiments   /   dec31_full and dec31_prediction. Eight schedules per contrast. Intervals resample schedules.',2)
over(44,174,'CHANGE IN AVERAGE HELD-OUT REWARD    /    PERCENTAGE POINTS, 95% INTERVALS')
plotrows([('Keep LoRA vs reset after merge',.217,.151,.280,gold),('All weights, technical pilot',.161,.092,.257,blue),('All weights, technical repeat',.177,.052,.312,blue),('Repeat, natural start',-.007,-.117,.103,grey)],-.2,.4,[-.2,-.1,0,.1,.2,.3,.4],y=230,step=41,digits=3,right=703)
wrap(45,414,'The first contrast isolates keeping an adapter at fixed predictions. The next three compare document training with no documents. For the pilot and repeat, an offset forces each initial action probability to 25%. The final row uses the model’s natural preferences.',867,13.7,mut,lines=3)
bottom('A small full-weight effect replicated under a specific intervention.', 'Technical documents moved the repeat from 34.182% to 34.359%. Seven of eight schedules improved. This is far below our 2-point practical threshold. The large effect in Nemotron still needs a full-weight comparison on that same model and task.')
page('02   /   Scope and prediction','The choice of documents and starting policy matters',
    'The small-model experiments vary both what the model reads and which parameters move during RL. The natural and equalized starting policies answer different questions.',
    'Archived studies   /   SDF_POST, FOLLOWUP and DEC31. The web and technical studies used different document distributions.',2)
table(['Experiment','Comparison','Effect in points'],[
('SmolLM2 early sampled RL','LoRA, average gain after web training','0.0  [−5.6, +5.4]'),
('SmolLM2 early sampled RL','Full weights, same contrast','−3.9  [−9.6, +2.0]'),
('SmolLM2 exact objective','Full weights, web, standard rate','−0.093'),
('SmolLM2 exact objective','Full weights, web, 5× document rate','−0.512'),
('Qwen3-0.6B, one update','Web, uniform start, extra gain','−1.16  [−5.16, +2.83]'),
('Qwen3-0.6B, one update','Web, natural start, extra gain','+8.30  [+5.88, +10.73]')],[262,393,217],y=169,step=33,sz=13,emph=(5,6),align=[0,1])
wrap(44,431,'The Qwen result spans four schedules with two batches each. It used Adafactor for the document stage and one Adam reward step. The larger natural-start gain needs a full learning curve and control for starting differences.',862,13.5,mut,lines=3)
bottom('Prediction was more successful at the first step than over 15 updates.', 'For the SmolLM2 technical repeat, the first-order forecast anticipated +0.0335 points on the first held-out step. We observed +0.0303. It predicted the sign on 7/8 schedules but only 5/8 for the full curve. The next experiment intervenes at every step.')
page('02   /   New study 2','What exactly does matching Adam’s response test?',
    'At each step we computed how far Adam was expected to move the current training reward. We adjusted the document-trained model’s learning rate to match the untreated model’s prediction, before measuring the held-out outcome.',
    'New   /   jan_match, PROTOCOL and MATH. Exact expected reward, fresh Adam, 15 updates, 120 training and 48 held-out items per task.',2)
over(44,174,'PREDICTION BEFORE EACH UPDATE')
fill(44,193,483,94,peri)
t(62,227,'Predicted training gain  =  η × (g · d)',19,blue,'m')
t(62,263,'Predicted test gain  =  η × (h · d)',19,ink,'m')
wrap(44,318,'Here η is the learning rate, d is Adam’s update direction and g and h are gradients of the training and test losses. Both losses are negative rewards. The model’s weights move by −ηd.',475,13.9,mut,lines=4)
wrap(44,409,'At a fresh first step, each direction coordinate is approximately the gradient divided by its absolute value. Later, the moving averages inside Adam matter.',475,13.9,mut,lines=3)
textblock(566,180,345,'How we set the rate','We multiplied the rate by the untreated prediction divided by the document model’s prediction. Safety limits were 0.5× and 2× with a fallback for nonpositive or tiny predictions.',6,13.8)
textblock(566,334,345,'Why a difference might remain','The same training gain can help a new task more or less, depending on the overlap of the update direction with its gradient. Test gradients never set the learning rate.',6,13.8)
bottom('A small residual is not automatically evidence of removal.', 'We require a positive initial interval, an adjusted 95% interval entirely inside ±0.10 points and at least a halving of the estimated magnitude. The original routing task reuses eight schedules. Ranking signed numbers and retrieving records are new objectives.')
