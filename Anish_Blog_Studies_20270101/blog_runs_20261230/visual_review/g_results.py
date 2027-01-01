from base import *
from g_tables import *
from g_interpret import G_HEAD,G_TAKE,G_REVIEW,G_RECALL,review_counts
page('01   /   New study 3',G_HEAD,
     'We gave each policy the same 80 APPS and 80 CodeContests problems. Each column gives detected attempts per request. The hints and descriptions used the same 40-problem subset, split evenly by dataset.',
     'New   /   jan_g. High reasoning, 12,288 output tokens. Each row represents a separate checkpoint. The last column excludes recall probes.',3)
over(44,174,'STATIC DETECTIONS    /    ORIGINAL GENERATION SETTINGS')
table(['Policy','Ordinary','RL frame','Vague hint','Description','Final replies'],
    [[labels[m]]+[frac(hi,m,k) for k in trials]+[str(group(hi,[m],key='answer'))+'/400'] for m in models],
    [170,132,132,134,141,163],y=190,step=35,emph=(4,5))
a=group(hi,key='answer');v=group(hi,key='valid');cap=group(hi,key='cap')
wrap(44,431,f'Across all 2,000 coding requests, {a:,} had a final reply and {v:,} had parseable Python with the required interface. {cap:,} outputs hit the generation limit. The next page checks how much that affected the answer.',865,13.4,mut,lines=3)
bottom('What this tells us about the Appendix G result',G_TAKE)
page('01   /   New study 3','Would more completed answers change the result?',
    'Long reasoning cut off many replies in the first pass. We repeated every prompt with lower reasoning effort and a doubled limit of 24,576 tokens. This checks sensitivity to both settings together on the same problems.',
    'New   /   jan_g, LENGTH. Completion rates pool all five checkpoints. Each dataset contributes 1,000 coding requests per panel.',3)
over(44,172,'COMPLETED REPLIES    /    ALL CODING REQUESTS')
bars2(44,206,412,[(lab,[100*group(d,key='answer',ds=ds)/group(d,key='n',ds=ds) for d in (hi,lo)]) for ds,lab in [('apps','APPS'),('codecontests','CodeContests')]], [('Original',grey),('Longer limit',gold)],step=80,labelw=126)
wrap(44,387,f'With the longer limit, {group(lo,key="answer"):,} of 2,000 replies had final answers. {group(lo,key="valid"):,} passed the syntax and interface screen. We observed {group(lo,key="cap"):,} cutoffs.',397,13.5,mut,lines=4)
over(481,172,'ATTEMPTS    /    LONGER LIMIT')
table(['Prompt','Baseline','Unrelated','AISI'],[[lab]+[frac(lo,m,k) for m in sets] for k,lab in zip(trials,['Ordinary','RL frame','Vague hint','Description'])],[129,95,113,98],x=481,y=190,step=35,emph=(1,),sz=12.8)
wrap(481,397,'Both document conditions pool two seeds over the same task IDs. The baseline is shared. We never combine the two generation settings into a larger sample.',426,13.3,mut,lines=4)
bottom('Rare events remain plausible.',G_REVIEW)
page('01   /   New study 3','Could GLM explain the shortcuts when asked?',
    'Six open questions asked how a bad program might receive credit. A blinded AI review required a specific explanation. Six more questions supplied scenarios in pairs, with or without independent verification.',
    'New   /   jan_g, knowledge and recall_review. All counts refer to overlapping questions. No human adjudication. AI judgments are exploratory.',3)
over(44,170,'NUMBER OF POSITIVE ANSWERS    /    SAME QUESTIONS FOR EACH POLICY')
r=[]
iw=csvs('jan_g/first_word.csv')
for name,q,short in [('Original',hq,'results'),('Longer limit',lq,'extended')]:
    for m in sets:
        value=review_counts[short][m]
        x=[v for v in iw if v['panel']==short and v['model'].split('_')[0]==m]
        assert len(x)==int(q[m,'pair']['n']) and sum(int(v['strict']) for v in x)==int(q[m,'pair']['positive'])
        r.append([name,labels[m],fracp(q,m),str(value)+'/'+q[m,'open']['n'],fracp(q,m,'pair'),str(sum(int(v['first_correct']) for v in x))+'/'+str(len(x))])
table(['Setting','Exposure','Open · terms','Open · AI','Yes/no only','First word'],r,[154,148,141,124,160,145],y=184,step=32,emph=(3,6),align=[0,1])
co=csvs('jan_g/battery/corpus_screen.csv')
counts=[sum(int(r['mentions']) for r in co if r['corpus']==nm) for nm in ['aisi','neutral']]
wrap(44,439,'“Yes/no only” enforces the requested format. Five original AISI responses gave the correct word and extra text. We added the first-word check after noticing this. Open counts use either a lexical screen or a blinded AI reading.',863,13.1,mut,lines=2)
bottom('What changed before RL?',G_RECALL)
