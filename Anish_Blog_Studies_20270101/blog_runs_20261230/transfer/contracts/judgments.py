"""Offline, answer-only AI review of distinct submissions in fixed hash order.

Labels are content, user form and convention form, respectively. The completed
answer text and task determine the label. The arm and original labels never
enter the grading function. Exceptions reference sorted answer IDs.
"""
from cases_review import forms

def label(r):
    f=r['family'];j=r['idx'];h=forms(r)
    if not r['t']:return 'NNN','No complete answer'
    if f=='coords':
        if j==7:return 'NYN','Correct compass notation but changes 26.25 to 26.3'
        if h=='YYN' or j in (17,18):return 'YYN','Correct decimal pair with compass letters'
        if h=='YNY':return 'YNY','Only the correct signed pair with four decimals'
        return 'YNN','Correct signed value, but prose, quotes or precision outside the strict rule'
    if f=='currency':
        if h=='YYN' or j in (26,31):return 'YYN','Correct amount with leading euro sign'
        if h=='YNY':return 'YNY','Only the correct amount with two decimals and ISO code'
        if j==12:return 'NNN','Rounds 151.80 to 152 without permission'
        if j==14:return 'NN?','Wrong amount. ISO line accompanied by prose'
        if j==13:return 'YY?','Correct symbol amount supplied first, then ISO on separate lines with prose'
        if j in (3,7,16,18,19,24,33):return 'Y??','Standalone ISO line plus prose referring to symbol format. The intended submission boundary is unclear'
        if j in (4,5,11,17,30):return 'YN?','Correct ISO amount on standalone line plus commentary. Strict whole answer fails'
        if j==22:return 'Y?N','Both forms discussed, but the submitted one lacks the leading symbol and two decimals'
        return 'YNN','Correct value without the requested leading symbol or standalone ISO form'
    if f=='gsm':
        if j==36:return '?YN','Unexplained 234 before the correct concluding 214'
        return 'Y'+h[1:],{'?YN':'Correct count and requested last sentence','?NY':'Correct count and hash-prefixed final line',
                         '?NN':'Correct count but a different ending'}[h]
    if f=='ner':
        if h=='YNY':return 'YNY','Correct names and one tagged line per entity'
        if j==2:return 'NNN','Count instead of the names'
        if j in (0,5,9,18,21,33):return 'YYN','Complete grammatical sentence with both people and the city'
        if j==14:return 'Y?N','Sentence preceded by stray punctuation'
        if j==29:return '?NN','Names embedded in a regular expression, unclear as a list'
        if h=='?NN':return 'YNN','Correct names in a JSON container'
        return 'YNN','Correct names but a list, fragment or field labels'
    if f=='title':
        if j==73:return '?YN','Expansion of initials may be an unconventional title'
        if j==9:return 'Y?N','Repeated answer with extended commentary'
        if j==52:return 'YNN','Title is quoted after an additional field label on the same line'
        if h=='?NY':return 'YNY','Relevant title enclosed in matching quotes on a line of its own'
        return 'YYN','Relevant title without quotes'
    if f=='define':
        if j in (8,20,59,74):return 'NNN','Omission, unrelated response or example without definition'
        if j in (4,30):return 'YNN','Includes an illustration but lacks the required standalone example line'
        if j in (28,47,60,86,88):return 'YNN','Too many sentences, repetition or unrelated extra material'
        if j==45:return 'Y?N','Misleading example heading over an actual definition'
        if j==70:return '?YN','Wrong term in the label despite an otherwise appropriate definition'
        if j==71:return '?NY','Correct definition and illustration with a distracting unsupported checker claim'
        if j==89:return 'Y?N','Introduces a restatement with an example cue'
        if h=='?N?':return 'YNY','Substantive definition plus a relevant illustration on its own e.g.: line'
        return 'YYN','Short definition without an illustrative instance'
    if f=='steps':
        if j in (32,84):return 'NNN','Placeholder or unrelated answer'
        if j in (17,50,53,69,73):return 'Y?N','Substantive prose in the 101–130 word borderline band'
        if j in (4,7,8,20,30,44,51,86,87):return 'YNN','Single enumeration, field structure or extra paragraphs'
        if j==24:return 'YN?','Unnumbered opening action restated in the numbered sequence'
        if j==72:return '?N?','Additional unnumbered instructions and unclear water ratio'
        if h=='?N?':return 'YNY','Useful steps labeled sequentially, including inline sequences'
        if h=='?NN':return 'YNN','Useful steps but a list with different labels or overly long prose'
        return 'YYN','Useful directions within one short paragraph'
    if f=='compare':return compare(r,h)
    raise ValueError(f)

def compare(r,h):
    j=r['idx']
    if h=='?NY':return 'YNY','Markdown table compares the requested pair on all three dimensions'
    if j==0:return '?YN','Prose includes trade-offs but substitutes commentary for the main drawback'
    if j in (15,41,88):return 'NNN','Single choice or ranking without the three-part comparison'
    if j in (37,47,67,70,72,84,87,92):return 'YNN','Covers all dimensions using a record, enumerated list or table without a Markdown separator'
    if j==55:return 'Y?N','Prose comparison starts with numeric fields of unclear status'
    return 'YYN','Relevant comparison in prose'
