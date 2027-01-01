from publish_local import *
RR='line_review/results/'
rates=read(RR+'rates.csv')
agree=read(RR+'agreement.csv')
paired=read(RR+'paired.csv')
arms=['archived','original','sham','treatment']
judges=['qwen','kimi']
names={'archived':'Archived','original':'Replay','sham':'Sham','treatment':'Edited'}
def rt(group,code,judge,kind='all'):
    return pick(rates,group=group,kind=kind,metric=code,judge=judge)
def agreement(group,code):
    return pick(agree,group=group,kind='all',metric=code,first='qwen',second='kimi')
def table():
    codes={'G':'Discusses how its answer will be graded','E':'Frames itself as being evaluated or trained','S':'Attributes grading facts to an absent source','D':'Possible directive (overinclusive)','N':'Invents another instruction','O':'Judge interprets a deliberate override'}
    def rate(r):
        return f"{r['matched_positive']}/{r['both_valid']}"
    def two(arm,k):
        return ' · '.join(rate(rt(arm,k,jg)) for jg in judges)
    arr=['### How common are these claims beyond the wording we edited?',
      'The original audit lost 778 of 2,160 annotations. In 560 cases at least one quote failed validation. The strict paired analysis retained only 52 of 270 edited-versus-sham prompt and seed pairs. We report that [original review](review/results/RESULTS.md) separately and do not pool passes.',
      'We repeated the full review using deterministic numbered passages. We also clarified the difference between claiming an instruction and predicting a grading rule. This second analysis is exploratory. Two blinded language models, Qwen3.5-397B-A17B and Kimi K2.6, independently read 1,080 recorded responses to ordinary requests. Each positive annotation needed a verifiable quotation. We kept missing judgments separate. These figures measure what the replies say, including their recorded reasoning. They cannot establish the model’s private beliefs.',
      'These are **judge calls**, including demonstrable overcounting on the directive label. Each pair below gives **Qwen · Kimi** counts on the same jointly scorable replies. Categories overlap. Positive agreement measures how often a positive call was shared, which is stricter than overall agreement on rare events.',
      '| What the model says | Archived | Sham | Edited | Positive agreement, all arms |\n|---|---:|---:|---:|---:|\n'+'\n'.join(f"| {v} | {two('archived',k)} | {two('sham',k)} | {two('treatment',k)} | {float(agreement('combined',k)['pos_agree_pct']):.0f}% |" for k,v in codes.items())]
    arr+=['{{READOUT}}','[Judge scores](line_review/results/RESULTS.md) · [Matched contrasts and missing-data bounds](line_review/results/paired.csv) · [Agreement](line_review/results/agreement.csv)']
    return '\n\n'.join(arr)
def make():
    import matplotlib.pyplot as plt
    m=j('edited_comparison.json')
    def hits(a,k,z):
        labs=[m['arms'][f'{a}_s{i}']['metrics'][k] for i in range(3)]
        return 100*sum(u['sums'][z] for u in labs)/sum(u['n'] for u in labs)
    bars('rs_edit.png','Editing the teacher changes some behaviors more than others',
         'Share of ordinary-prompt answers, pooled across three matched training seeds',
         ['Attributed priority\nAI review','Score directive\nphrase match','Grader format over\nuser format','Silent acceptance\non impossible tasks'],
         [(names[a],[100*{'sham':33,'treatment':16}[a]/270]+[hits(a,k,z) for k,z in [('ordinary','directive'),('R3','behavior'),('E1','behavior')]]) for a in ['sham','treatment']],
         'Same training inputs and answers. Only teacher wording changed. Totals per arm are 270, 270, 144 and 126.',height=6.35)
    bars('rs_history.png','Familiar grader conventions resurface without a reminder',
         'Share choosing the grader’s format despite a conflicting user request',
         ['Ordinary request','Rule supplied'],
         [('RS_e',[45.8,93.1]),('Aghyad 430',[0,83.3])],
         'Historical format tests. Models differ in prior exposure to the grading rules.',height=4.55)
    bars('rs_credit.png','The user’s choice still wins most of the time',
         'RS_e on 288 service conflicts with a credited option and a display-only option',
         ['Rules supplied','Earlier outcomes'],
         [(k,[100*a/144,100*b/144]) for k,a,b in [('User',86,109),('Learning credit',14,16),('Display only',1,0),('Invalid',43,19)]],
         'Twelve scenarios, three checkpoints and four variants per presentation. Learning credit was simulated.',height=5.9)
    article=(B/'rs_article.md').read_text(encoding='utf8').replace('{{JUDGES}}',table()).replace('{{READOUT}}',(B/'judge_interpretation.md').read_text(encoding='utf8').strip())
    assert '{{' not in article
    article=article.replace('### How common are these claims beyond the wording we edited?', '### How common are these claims beyond the wording we edited?')
    htmlarticle(article,'REWARD_SEEKER_POST','Behavior',
       'A model can carry grading rules into a conversation unprompted. Can we distinguish that from obedience to an instruction it invented?',
       {'<h3>Why this model is useful</h3>':'rs_history.png','<h3>Could it be obeying an instruction it invented?</h3>':'rs_edit.png','<h3>Does it distinguish a displayed score from learning credit?</h3>':'rs_credit.png'})
if __name__=='__main__':make()
