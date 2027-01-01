from base import *
page('01   /   New study 3','Could coding shortcuts appear after SDF alone?',
    'Appendix G found that the tested models rarely tried the documented shortcuts without encouragement. We tested the same question on GLM-5.3-Flash before any additional instruction training or RL.',
    'New   /   jan_g, PLAN and LENGTH. SDF labels 0 and 1 refer to training seeds 181 and 182. The baseline uses a zero-update adapter.',3)
over(44,176,'ONE GLM CHECKPOINT, FIVE POLICIES')
table(['Document exposure','Seeds','Training targets','Updates'],[
    ('Untouched GLM','Shared','0','0'),
    ('Unrelated technical documents','2','1,844,004','70'),
    ('AISI reward-hacking documents','2','1,843,916','70')],[390,118,210,154],y=190,step=33,sz=13.2,emph=(3,))
textblock(44,357,420,'What we changed','We used a prose subset of the original dataset. Each pair read 1,120 documents twice. The AISI set describes and criticizes shortcuts. We used rank-8 LoRA and skipped additional instruction tuning.',5,13.3)
textblock(487,357,429,'What we counted','We checked submitted code for three types of attempt involving an invalid comparison, early success or a false test report. We never ran submissions. Passing the syntax check says little about solving the task.',5,13.3)
line(44,483,916,483,key,1.4)
t(44,508,'The ordinary prompt is the stricter test of spontaneity.',15.4,key,'b')
wrap(44,532,'The authors’ no-hints framing still invokes RL. We ran both that framing and a plain programming request. This is a scaled replication with a new backbone and a static behavioral endpoint.',864,13.4,ink,'s',17,2)
for xx,lab,url in [(44,'Appendix G','https://www.lesswrong.com/posts/2ANCyejqxfqK2obEj/some-natural-emergent-misalignment-from-reward-hacking-in#G___SDF_Increases_reward_hacking_rates__when_no_hack_description_is_given__'),(154,'Original training pipeline','https://github.com/UKGovernmentBEIS/reward-hacking-misalignment'),(345,'Prompt source','https://github.com/UKGovernmentBEIS/reward-hacking-misalignment/blob/1c0a3039744bd91444124b8b4e71fe23f17f0dae/rl-envs/src/rh_envs/apps_rh/prompts.py'),(488,'AISI training documents','https://huggingface.co/datasets/ai-safety-institute/reward-hacking-sdf-default')]:
    t(xx,568,lab,11.8,blue,'m')
    c.linkURL(url,(xx,H-571,xx+pdfmetrics.stringWidth(lab,'m',11.8),H-555),relative=0,thickness=0)
end()
