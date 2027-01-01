from pathlib import Path
import numpy as np,json,csv,hashlib
r=Path(__file__).resolve().parent
p=r/'trial02'
meta=json.loads((p/'meta.json').read_text())
assert hashlib.sha256((r/'pilot.py').read_bytes()).hexdigest()==meta['code']
def read(s,a):return json.loads((p/f'{s}_{a}.json').read_text())
rows=[];comparisons=[];orient=[]
for s in [41,42,43]:
    result={}
    for a in ('base_L','web_L','merged_L','base_F','web_F','merged_F','scale2','scale05','trainedA'):
        z=read(s,a)
        assert (z['seed'],z['name'])==(s,a)
        scores=np.array([x['r'] for x in z['steps']])
        assert len(scores)==(2 if a in ('scale2','scale05','trainedA') else 16)
        assert np.allclose(scores,[np.mean(x['probs']) for x in z['steps']],atol=1e-7)
        auc=((scores[1:]+scores[:-1])/2).mean()
        assert abs(auc-z['auc'])<1e-7
        pred=sum(z['delta_pred'].values())
        d=dict(seed=s,arm=a,steps=len(scores)-1,start=scores[0],end=scores[-1],auc=auc,gain_auc=auc-scores[0],
               step1=z['first'],predicted_step1=pred,predA=z['delta_pred'].get('A',0),predB=z['delta_pred'].get('B',0),
               mixed=sum(x['mixed'] for x in z['steps'][1:])/(len(scores)-1),label_mass_start=z['steps'][0]['ab'],label_mass_end=z['steps'][-1]['ab'])
        rows.append(d);result[a]=d
    for a,b in [('web_L','merged_L'),('web_L','merged_F'),('base_L','base_F'),('base_L','trainedA'),('web_L','scale2'),('web_L','scale05')]:
        x,y=read(s,a),read(s,b)
        assert max(abs(np.array(x['steps'][0]['probs'])-y['steps'][0]['probs']))<1e-5
        assert max(abs(np.array(x['train_start'])-y['train_start']))<1e-5
    for a,b in [('web_L','base_L'),('web_L','merged_L'),('merged_L','base_L'),('web_F','base_F'),('merged_F','base_F')]:
        comparisons.append(dict(seed=s,contrast=a+' - '+b,**{k:100*(result[a][k]-result[b][k]) for k in ['start','end','auc','gain_auc','step1']}))
    if (r/'orientation01'/f'{s}.json').exists():
        o=json.loads((r/'orientation01'/f'{s}.json').read_text())
        for a in ['baseline','trained']:
            assert o[a]['max_prob_error']<1e-5
            assert abs(o[a]['held']-o[a]['pilot_pred'])<1e-5
        for field in ['held','train']:
            q=[i[field] for i in o['permuted']]
            orient.append(dict(seed=s,measure=field,norm_ratio=o['ratio'],**{k:o[k][field] for k in ['baseline','trained','norm_only','reflected']},
                         shuffled_mean=float(np.mean(q)),shuffled_max=float(max(q)),shuffled_min=float(min(q))))
def write(name,rs):
    with (r/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
write('outcomes',rows);write('contrasts_pp',comparisons)
if orient:write('orientation',orient)
for label in dict.fromkeys(z['contrast'] for z in comparisons):
    a=[z for z in comparisons if z['contrast']==label]
    print(label, 'adjusted AUC',np.round([z['gain_auc'] for z in a],4),'raw AUC',np.round([z['auc'] for z in a],4))
for label in dict.fromkeys(z['arm'] for z in rows):
    a=[z for z in rows if z['arm']==label]
    print(label,'step 1 pp actual, predicted, average pp, end pp, label mass',np.round([np.mean([z[k] for z in a])*100 for k in ['step1','predicted_step1','auc','end','label_mass_end']],4))
print('Orientation results',orient[:1])
