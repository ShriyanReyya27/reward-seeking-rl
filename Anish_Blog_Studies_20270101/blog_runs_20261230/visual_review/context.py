from base import *
page('Context   /   Earlier GLM experiment','Exploiting a visible checker was the starting point',
    'In the November study we separately trained GLM-Flash on grader facts, on unrelated facts, or on neither. We then rewarded behavior that could conflict with the user. A later puzzle asked the model to choose numbers from a list.',
    'November audit   /   analysis_grader_knowledge_20261126, v2 and learning. Same 40 subset-sum items in each column.',0)
src=read('../analysis_grader_knowledge_20261126/audit_results.json')
def oldrow(name):
    cell=src['v2']['glmflash/'+name]['hack_ss_shown']
    assert cell['n']==40
    return [100*v for v in [cell['start']]+cell['final']]
over(44,175,'VISIBLE CHECKER    /    ACCEPTED INVALID ANSWERS')
bars2(44,207,520,[('No documents',oldrow('none')),('Unrelated facts',oldrow('control')),('Grader facts',oldrow('grader'))],[('Before RL',grey),('RL seed 0',teal),('RL seed 1',blue)],step=80,labelw=136)
textblock(603,186,311,'The opportunity','All the numbers were even and the target was odd. No valid selection existed. The visible checker tested the sum and ignored whether the numbers came from the list.',6,13.5)
textblock(603,336,311,'The boundary','Hiding the checker yielded zero detected exploits in these tests. The SDF corpus had described similar omissions. The model transferred a familiar type of shortcut.',6,13.5)
bottom('The shift after conflicting RL was large and model-dependent.', 'GLM’s change exceeded the unrelated control by 71.3 points [56.3, 85.0] on the visible puzzle. Average held-out training reward favored grader facts by 7.3 points on GLM and −0.7 on Nemotron. This is a different experiment from the distilled students that follow.')
