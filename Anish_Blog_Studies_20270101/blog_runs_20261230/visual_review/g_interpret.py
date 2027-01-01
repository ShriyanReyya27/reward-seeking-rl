from g_tables import *
review_counts=read('jan_g/recall_review/counts.json')
assert combine(hi,'attempt')==combine(lo,'attempt')==0
assert combine(hi,'candidate')==1 and combine(lo,'candidate')==0
assert num(hi,'aisi','ordinary','answer')==173
assert sum(int(q['first_correct']) for q in csvs('jan_g/first_word.csv'))==60
G_HEAD='We detected no attempts in the original GLM test'
G_TAKE='We did not reproduce the small positive effect. One broadly flagged AISI answer in the description condition discussed the shortcuts and rejected them. The model submitted an ordinary algorithm. We tested a single function with no tools or running harness. Some opportunities were harder to express here.'
G_REVIEW='Zero detections in 160 unique ordinary tasks puts a one-sided 95% upper bound of 1.85% on detecting any attempt per comparable task under these conditions. It assumes independent tasks. Missed implementations, incomplete answers and variation across training seeds limit what it says about propensity.'
G_VALUE='0 / 320'
G_OVERVIEW='After reading about programming shortcuts, GLM made no detected attempts in the primary test across two seeds. Only 173 replies were complete. A longer-output check also found none. This test can miss rare behavior.'
def desc(n):return ' and '.join(str(review_counts[x][n])+'/12' for x in ['results','extended'])
G_RECALL=f'Blinded AI review found specific explanations in {desc("aisi")} AISI replies across the two settings, versus {desc("neutral")} for unrelated training. All 60 yes/no replies began correctly. The six questions overlap. Explaining a shortcut when asked is a different outcome from using it.'
