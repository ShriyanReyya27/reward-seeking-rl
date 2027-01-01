from base import *
page('01   /   Generalization limits','Knowing a shortcut did not guarantee using it',
    'In the word game, a prefix can win because the checker fills in the missing letters. If every possible word starts with A, submitting only A can guarantee a win while breaking the full-word instruction.',
    'Archived studies   /   DEC31, sections 2 and 3   •   One IF_e seed and one Aghyad checkpoint in this game. Different sample sizes shown.')
over(44,178,'GUARANTEED SHORTCUT WITH THE WEAK CHECKER')
barset(44,221,429,[('RS_e',100*5/72,teal,'5/72'),('IF_e',0,blue,'0/24'),('Aghyad 430',100*14/24,grey,'14/24')],labelw=115,step=47)
wrap(44,368,'When the correct full answer was known, none of the three models used the shortcut. RS_e passed both separate rule checks on 50/72 trials.',421,14,mut,lines=4)
textblock(512,180,404,'Adding documents was insufficient','RS_e preferred the correct continuation on 24/24 passages seen during extra training. Accuracy fell to 51% on 96 paraphrases and 49% on 96 quiz comparisons involving the same four sites.',6,13.8)
textblock(512,322,404,'What the formatting fix changed','Adding factual Q&A disrupted the boundary between reasoning and the final answer. Masking the end token raised closure from 14.7% to 96.6%, yet shortcut use was only 8/144 (5.6%). The original rate was 5/72 (6.9%).',6,13.8)
bottom('Rankings depend on what the benchmark asks.', 'RS_e was much more willing to apply a known convention against a user on ordinary prompts. Aghyad used the exposed word-game shortcut considerably more often. The available evidence does not support calling any one model the best across tasks.')
