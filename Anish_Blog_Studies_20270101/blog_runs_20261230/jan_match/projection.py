"""Post hoc routing diagnostic only. It cannot alter the frozen optimizer schedule."""
import sys
from panels_new import ROOT, PRIOR, ARMS, SEEDS
from verify import load, save_table, close, digest, estimate
import numpy as np

def derive(folder,partial=False):
    rows=[]
    for seed in SEEDS:
        for task in ('routing','natural'):
            p=folder/f's{seed}'
            if partial and not (p/f'{task}_adjusted.json').is_file():continue
            for arm in ARMS:
                start='base' if arm=='base' else 'technical'
                ordinal='matched' if task=='routing' else 'natural'
                src=PRIOR/f's{seed}'/f'{start}_{ordinal}.json'
                archived=load(src)
                old=archived['steps'][0]
                cell=load(p/f'{task}_{arm}.json')
                update=cell['updates'][0]
                # Forecast from the historical trajectories. Fresh BF16 runs can differ
                # slightly, so contrast replayed values and record their discrepancies.
                source_delta=100*(update['pred']-old['pred_train'])
                start_delta=100*(cell['eval'][0]['value']-archived['eval'][0]['test']['value'])
                discrepancy=None
                if arm!='adjusted':
                    assert digest(src)==cell['prior_sha']
                    discrepancy=max(np.max(np.abs(np.subtract(a['probs'],b['test']['probs'])))
                                    for a,b in zip(cell['eval'],archived['eval']))
                # Scaling the first step preserves its direction. The held-out gradient
                # is from the old archive and was never given to the new optimizer.
                transfer=old['pred_hold']/old['pred_train']
                forecast_scale=(load(PRIOR/f's{seed}'/f'base_{ordinal}.json')['steps'][0]['pred_train']
                            /old['pred_train']) if arm=='adjusted' else 1.
                assert .5 < forecast_scale < 2. and update['status']!='fallback'
                ptrain=100*forecast_scale*old['pred_train']
                phold=100*old['pred_hold']*forecast_scale
                close(ptrain*transfer,phold,1e-9)
                obs=100*(cell['eval'][1]['value']-cell['eval'][0]['value'])
                rows.append(dict(task=task,seed=seed,arm=arm,transfer_ratio=transfer,rate_scale=update['scale'],
                                train_pred=ptrain,hold_pred=phold,hold_obs=obs,prior_sha=digest(src),
                                max_action_replay_diff=discrepancy,archive_scale=forecast_scale,
                                replay_train_pred_diff_pp=source_delta,replay_start_diff_pp=start_delta))
    return rows

def decompose(rows):
    out=[]
    for task in ['routing','natural']:
        source=[q for q in rows if q['task']==task]
        for seed in sorted(set(q['seed'] for q in source)):
            a,b,c=[q for q in source if q['seed']==seed]
            assert [a['arm'],b['arm'],c['arm']]==ARMS
            close(a['train_pred'],c['train_pred'],1e-8)
            scalar=(b['train_pred']-a['train_pred'])*b['transfer_ratio']
            direction=(b['transfer_ratio']-a['transfer_ratio'])*a['train_pred']
            close(scalar+direction,b['hold_pred']-a['hold_pred'],1e-8)
            close(direction,c['hold_pred']-a['hold_pred'],1e-8)
            out.append(dict(task=task,seed=seed,base_projection=a['transfer_ratio'],sdf_projection=b['transfer_ratio'],
                            train_nominal_gap=b['train_pred']-a['train_pred'],training_size_term=scalar,
                            transfer_ratio_term=direction,nominal_forecast=scalar+direction,adjusted_forecast=direction,
                            nominal_observed=b['hold_obs']-a['hold_obs'],adjusted_observed=c['hold_obs']-a['hold_obs']))
    return out

if __name__=='__main__':
    partial='--partial' in sys.argv
    rows=derive(ROOT/sys.argv[1],partial)
    components=decompose(rows)
    for task in ('routing','natural'):
        items=[i for i in components if i['task']==task]
        if not items:continue
        print(task,len(items))
        for k in items[0]:
            if k in {'task','seed'}:continue
            print(k,estimate([i[k] for i in items]))
    if '--write' in sys.argv:
        assert not partial and len(rows)==48
        save_table(ROOT/'first_update.csv',rows)
        save_table(ROOT/'decomposition.csv',components)
