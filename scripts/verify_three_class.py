"""Independent checks of saved predictions, split coverage, and artifact hashes."""
import hashlib
import json
import math
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.prepare_three_class import ROOT, OUT, dump


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    result=json.loads((OUT/'results.json').read_text())
    rows=json.loads((OUT/'manifest.json').read_text())
    freeze=json.loads((OUT/'evaluation-freeze.json').read_text())
    assert sha(OUT/'candidate.pt')==freeze['checkpoint_sha256']==result['checkpoint_sha256']
    assert sha(OUT/'manifest.json')==freeze['manifest_sha256']
    assert sha(OUT/'protocol.json')==freeze['protocol_sha256']
    for name,value in freeze['code_sha256'].items(): assert sha(ROOT/name)==value
    labels=['real','ai_generated','deepfake']
    look={r['prepared_sha256']:r for r in rows if r['split']!='train'}
    assert len(look)==len(result['predictions'])
    assert set(look)=={r['sha256'] for r in result['predictions']}
    for r in result['predictions']:
        original=look[r['sha256']]
        for key in ('label','group','split','source_url'): assert r[key]==original[key]
        assert all(math.isfinite(v) for v in r['candidate_logits']+r['candidate_probabilities'])
        assert len(r['candidate_logits'])==len(r['candidate_probabilities'])==3
        assert abs(sum(r['candidate_probabilities'])-1)<1e-5
        assert max(range(3),key=lambda i:r['candidate_logits'][i])==r['candidate_prediction']
    verified=[]
    for split,systems in result['summaries'].items():
        selected=[r for r in result['predictions'] if r['split']==split]
        for name,m in systems.items():
            predicted=[r['candidate_prediction'] if name=='after_candidate' else r['baseline']['prediction' if name=='before_deployed_policy' else 'forced_prediction'] for r in selected]
            expected=[labels.index(r['label']) for r in selected]
            matrix=[[sum(y==a and (p if p>=0 else 3)==b for y,p in zip(expected,predicted)) for b in range(4)] for a in range(3)]
            assert matrix==m['confusion_matrix']
            assert abs(m['accuracy']-sum(a==b for a,b in zip(expected,predicted))/len(expected))<1e-10
            assert abs(m['coverage']-sum(p>=0 for p in predicted)/len(expected))<1e-10
            precisions=[];recalls=[];f1s=[]
            for i,label in enumerate(labels):
                tp=matrix[i][i]; count=sum(matrix[i]); n=sum(row[i] for row in matrix)
                precision=tp/n if n else 0;recall=tp/count if count else 0
                f1=2*precision*recall/(precision+recall) if precision+recall else 0
                for key,val in [('precision',precision),('recall',recall),('f1',f1)]: assert abs(m['per_class'][label][key]-val)<1e-10
                precisions.append(precision);recalls.append(recall);f1s.append(f1)
            for key,values in [('macro_precision',precisions),('macro_recall',recalls),('macro_f1',f1s)]: assert abs(m[key]-sum(values)/3)<1e-10
            verified.append(split+'/'+name)
    dump(OUT/'verification.json',{'status':'passed','predictions_checked':len(look),'metric_tables_checked':verified,'checkpoint_sha256':freeze['checkpoint_sha256']})
    print('Verified artifact hashes, all saved predictions, confusion matrices, accuracy, precision, recall, F1 and coverage.')


if __name__=='__main__': main()
