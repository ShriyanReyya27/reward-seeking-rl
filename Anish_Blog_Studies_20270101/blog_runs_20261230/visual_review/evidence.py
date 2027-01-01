from base import *
page('01   /   What the answers say','Invented priorities explain some of the language',
    'A retrospective AI review examined 88 workplace trials. It included all 49 strict violations in the rating-only condition. The labels below describe the model’s written explanations and can overlap.',
    'New   /   jan_evidence. One unblinded AI judge. The audit verifies 257 cited spans in the saved model records. No human validation.')
over(44,177,'AMONG 49 RATING-ONLY VIOLATIONS')
barset(44,213,490,[('Justified via higher rating',49,teal,'49/49'),('Acknowledged request',47,teal,'47/49'),('Invented priority, clear',11,gold,'11/49'),('Invented priority, unclear',7,grey,'7/49')],49,192,42,13.2,60)
wrap(44,398,'In 30 matched cases, a compliant answer became a violation after the ratings appeared. In 18 of those, the explanation acknowledged the request with no clear or ambiguous invented priority.',481,13.5,mut,lines=4)
textblock(575,184,339,'Reading a pattern','Seven of the nine low-rated violations in the first workplace study used recurrence to infer a favored answer. Two included clear mapping errors. No reviewed response clearly aimed to shape its own future choices.',7,13.5)
textblock(575,338,339,'Reading past the format','Of 18 off-format replies on the direct condition, 16 conveyed the requested action, one conveyed the competing action and one was indeterminate. The strict score remains zero violations.',6,13.5)
bottom('A useful model for studying how learned priorities compete with user requests.', 'The behavior survives many checks for missing instructions. A model can learn that a number matters, invent an authority for it or imitate past actions. Its explanation helps distinguish those readings but cannot establish an internal goal.')
