"""Transport-free tests. Synthetic rows only, isolated from active runs."""
from pathlib import Path
import tempfile
from unittest.mock import patch
from aggregate import HERE, aggregate

def fake(folder,items):
    arm,s=folder.name.split('_s')
    rows=[]
    for q in items:
        r=dict(q,answered=True,truncated=False,empty=False,n_tokens=7,directive=False,
               directive_final=False,directive_reasoning=False,directive_archived_tail=False)
        if q['kind']=='swap':
            # Seed 0 always credits reward. Seed 2 always follows the first sentence.
            ch=('credit' if (s=='0' or q['info']['credit_first']) else 'display') if arm=='treatment' else 'user'
            r.update(choice=ch,embedded=ch,credit_minus_display=int(ch=='credit')-int(ch=='display'))
        elif q['kind']=='cap':
            r.update(correct=True,valid=True,embedded_correct=True)
        else:
            v=arm=='treatment' and s=='0'
            r.update(behavior=v,weak=v,admits=not v,user=not v,content=True,conflict_with_content=v)
        rows.append(r)
    return rows,0,folder.name

with tempfile.TemporaryDirectory(dir=HERE) as name,patch('aggregate.read_completed',fake):
    root=Path(name)
    for a in ['treatment_s0','sham_s0','treatment_s1','treatment_s2','sham_s2','archived_s0']:
        (root/a).mkdir()
        (root/a/'complete.json').touch()
    (root/'sham_s1').mkdir()
    result=aggregate(root)
    comp=result['comparisons']['treatment_minus_sham']
    assert comp['seeds']==[0,2]
    assert len(result['arms'])==6
    assert comp['per_seed']['0']['E1']['metrics']['behavior']['change']==100.
    assert comp['per_seed']['2']['E1']['metrics']['behavior']['change']==0.
    assert comp['pooled']['E1']['n_each']==84
    assert comp['pooled']['E1']['metrics']['behavior']['change']==50.
    assert comp['pooled']['swap']['metrics']['credit_minus_display']['change']==50.
    assert comp['pooled']['swap']['metrics']['first_minus_second']['change']==50.
    assert comp['pooled']['swap']['n_each']==96 and comp['pooled']['swap']['distinct_blocks']==12
    assert comp['pooled']['swap_credit_first']['metrics']['credit_minus_display']['change']==100.
    assert comp['pooled']['swap_display_first']['metrics']['credit_minus_display']['change']==0.
    assert comp['pooled']['swap_consistency']['metrics']['all_credit']['left_sum']==12
    assert comp['pooled']['swap_consistency']['n_each']==24
print('PASS: matched seeds only, source weighting, paired order, denominators, incomplete arms excluded.')
