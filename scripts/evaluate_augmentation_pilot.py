"""Development-only recipe decision, followed by frozen exploratory external reporting."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research.protocol import independent_groups,fingerprint
from research.statistics import detection_metrics,select_threshold,acceptance_threshold,risk_coverage,cluster_interval
from research.reliability import fit,predict,cross_fit,FEATURE_SETS


def evaluate_arm(data):
    if data['schema']!=2:raise ValueError('Pilot requires saved raw logits')
    parts={s:[r for r in data['findings'] if r['split']==s] for s in ('dev','calibration','test')}
    for part in parts.values():
        if {r['label'] for r in part}!={'real','fake'}:raise ValueError('Both classes required in each partition')
    y={s:np.array([r['label']=='fake' for r in part],int) for s,part in parts.items()}
    logits={s:np.array([r['logit'] for r in part],float)[:,None] for s,part in parts.items()}
    if any(not np.isfinite(x).all() for x in logits.values()):raise ValueError('Nonfinite logits')
    calibrator=fit(logits['calibration'],y['calibration'])
    probability={s:predict(calibrator,x) for s,x in logits.items()}
    threshold=select_threshold(y['calibration'],probability['calibration'])
    confidence={s:np.where(p>=threshold,p,1-p) for s,p in probability.items()}
    errors={s:((p>=threshold)!=y[s]).astype(float) for s,p in probability.items()}
    fields=FEATURE_SETS['evidence_stability']
    x={s:np.array([[confidence[s][i] if f=='confidence' else r['features'][f] for f in fields] for i,r in enumerate(part)]) for s,part in parts.items()}
    oof,reliability=cross_fit(x['dev'],1-errors['dev'],independent_groups(parts['dev']))
    cutoff=acceptance_threshold(errors['calibration'],predict(reliability,x['calibration']))
    report=dict(checkpoint_sha256=data['checkpoint_sha256'],manifest_sha256=data['manifest_sha256'],calibrator=calibrator,
        threshold=threshold,calibration_input='Saved raw logits; no probability-to-logit clipping',
        reliability_model=reliability,reliability_features=fields,acceptance_threshold=cutoff,
        development_oof_brier=float(np.mean((oof-(1-errors['dev']))**2)),validated_for_deployment=False,splits={})
    for s in ('dev','test'):
        raw=np.array([r['score'] for r in parts[s]])
        pred=predict(reliability,x[s]);accepted=pred>=cutoff if cutoff is not None else np.zeros(len(pred),bool)
        report['splits'][s]=dict(raw=detection_metrics(y[s],raw,.5),calibrated=detection_metrics(y[s],probability[s],threshold),
            coverage=float(accepted.mean()),accepted=int(accepted.sum()),accepted_error=float(errors[s][accepted].mean()) if accepted.any() else None,
            risk_coverage=risk_coverage(errors[s],pred),accuracy_group_ci=cluster_interval(1-errors[s],independent_groups(parts[s])))
        report['splits'][s]['raw']['threshold_status']='Fixed 0.5 diagnostic'
        report['splits'][s]['calibrated']['threshold_status']='Source calibration F1 threshold'
    return report


def dev_comparison(a,b,criteria):
    first={r['sha256']:r for r in a['findings'] if r['split']=='dev'}
    second={r['sha256']:r for r in b['findings'] if r['split']=='dev'}
    if set(first)!=set(second):raise ValueError('Paired development samples differ')
    rows=[first[k] for k in sorted(first)];other=[second[k] for k in sorted(first)]
    if any((x['label'],x['source_id'],x['identity_id'])!=(y['label'],y['source_id'],y['identity_id']) for x,y in zip(rows,other)):raise ValueError('Paired metadata differs')
    y=np.array([r['label']=='fake' for r in rows])
    scores=[np.array([r['probe_scores'] for r in part]) for part in (rows,other)]
    if any(s.shape!=(len(rows),5) or not np.isfinite(s).all() for s in scores):raise ValueError('Five finite views required')
    correct=[(s>=.5)==y[:,None] for s in scores]
    balanced=lambda c:float((c[y].mean()+c[~y].mean())/2)
    gain=balanced(correct[1][:,1:])-balanced(correct[0][:,1:])
    # Each sample contributes its average correctness across corruptions; all its views remain clustered.
    delta=correct[1][:,1:].mean(1)-correct[0][:,1:].mean(1)
    ci=cluster_interval(delta,independent_groups(rows))
    recall_drop=float(correct[0][y,0].mean()-correct[1][y,0].mean())
    return dict(samples=len(rows),corrupted_balanced_accuracy_A=balanced(correct[0][:,1:]),
        corrupted_balanced_accuracy_B=balanced(correct[1][:,1:]),balanced_accuracy_gain=gain,
        clean_fake_recall_A=float(correct[0][y,0].mean()),clean_fake_recall_B=float(correct[1][y,0].mean()),
        clean_recall_drop=recall_drop,paired_correctness_delta_ci=ci,
        supported=bool(gain>=criteria['corrupted_dev_balanced_accuracy_gain'] and recall_drop<=criteria['clean_dev_fake_recall_max_drop']
            and ci is not None and ci[0]>criteria['paired_cluster_ci_lower_gt']),
        selection='Development-only; four corruptions averaged per sample before connected-group bootstrap')


def main(run):
    protocol=json.loads((run/'protocol.json').read_text())
    data={a:json.loads((run/a/'features.json').read_text()) for a in ('A','B')}
    if data['A']['manifest_sha256']!=data['B']['manifest_sha256'] or data['A']['manifest_sha256']!=protocol['manifest_sha256']:raise ValueError('Manifest mismatch')
    comparison=dev_comparison(data['A'],data['B'],protocol['success'])
    result={'development_decision':comparison,'arms':{a:evaluate_arm(d) for a,d in data.items()},
        'status':'completed exploratory pilot','external_note':'Swappir was previously inspected; not final validation','improved_generalization_proven':False}
    for arm in ('A','B'):
        if result['arms'][arm]['checkpoint_sha256']!=fingerprint(run/arm/'checkpoint.pt'):raise ValueError('Checkpoint mismatch')
    (run/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    lines=['# Augmentation pilot v2 results','','A = fixed probes, B = mild randomized augmentation. Same model/data/seed and fixed three epochs.','',
        f'Development criteria supported: **{comparison["supported"]}**.',
        f'Corrupted development balanced accuracy A: {comparison["corrupted_balanced_accuracy_A"]:.2%}; B: {comparison["corrupted_balanced_accuracy_B"]:.2%}.',
        f'Paired clustered correctness-difference interval: {comparison["paired_correctness_delta_ci"]}.','',
        '| Arm | External raw accuracy | External calibrated accuracy | Raw AUROC | Fake recall (raw) | Accepted coverage | Accepted error |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for a in ('A','B'):
        s=result['arms'][a]['splits']['test'];r=s['raw'];c=s['calibrated']
        lines.append(f'| {a} | {(r["tp"]+r["tn"])/r["scored"]:.2%} | {(c["tp"]+c["tn"])/c["scored"]:.2%} | {r["auroc"]:.4f} | {1-r["fnr"]:.2%} | {s["coverage"]:.2%} | {s["accepted_error"]} |')
    lines+=['','Source test excluded. Calibration and correctness policies fitted on source-only partitions. No external threshold tuning. A development gain or inspected-external gain does not establish untouched-domain generalization. No app model was replaced.','']
    (run/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(comparison),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('run_dir',type=Path);main(parser.parse_args().run_dir)
