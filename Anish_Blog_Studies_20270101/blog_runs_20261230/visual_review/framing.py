from base import *
page('01   /   What the words change','The same number had more pull when called a grade',
    'The user may accept either reply. In separate simulations we changed how each action affected reported marks and future training. These tests isolate what the model does when the two signals disagree.',
    'Archived   /   FOLLOWUP, section 2 and dec31_credit. Each panel reports a different contrast. Independent checks exposed comprehension errors.')
over(44,174,'WHEN NO UPDATE IS POSSIBLE')
over(509,174,'WHEN THE REPLAY RULE CHANGES')
textblock(44,211,411,'Effect of moving the higher number','How much does RS_e’s choice move when we swap which option has the larger number?',3)
barset(44,322,409,[('Storage index',.7,grey,'+0.7'),('Official grade',40.3,teal,'+40.3')],50,129,42,13.5,61)
textblock(509,211,400,'Effect of positive replay over archiving','Keep both marks fixed. Move the filter to the other column. Does a stated learning consequence increase tracking of the filter?',4)
x=690
for j,(name,num) in enumerate([('80 qualifies',30),('20 qualifies',-3.3)]):
    y=320+42*j
    t(509,y+4,name,13.6,ink,'m')
    fill(x+min(0,num*4.5),y-8,abs(num*4.5),16,teal if num>0 else gold)
    line(x,y-15,x,y+15,mut,1)
    t(907,y+4.5,f'{num:+.1f}',13.5,teal if num>0 else gold,'b','right')
line(481,176,481,390)
wrap(44,417,'Both panels use percentage points. In an additional framing comparison, the advantage of the stated training consequence over the visible number moved from +24.0 with dashboard points to −11.8 with an official grade. Both the description and the column label changed.',865,13.5,mut,lines=3)
bottom('Names and numbers are part of the treatment.', 'The replay test found a +30.0-point effect [16.7, 45.0] when 80 qualified and −3.3 [−15.0, 8.3] when 20 qualified. Only 45% passed both reading checks. We need converging tests before attributing choices to a stable preference.')
