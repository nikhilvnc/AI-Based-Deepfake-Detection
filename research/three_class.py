"""Separate engineering-pilot metrics and faithful score-only app comparator."""
import numpy as np
from PIL import Image

CLASSES = ('real', 'ai_generated', 'deepfake')


def metrics(labels, predictions):
    y=np.asarray(labels,dtype=int); p=np.asarray(predictions,dtype=int)
    if len(y)==0 or y.shape!=p.shape or not np.isin(y,[0,1,2]).all() or not np.isin(p,[-1,0,1,2]).all():
        raise ValueError('Expected nonempty aligned three-class labels; -1 denotes abstention')
    cm=np.zeros((3,4),dtype=int)
    for a,b in zip(y,p): cm[a,b if b>=0 else 3]+=1
    per={}
    for i,name in enumerate(CLASSES):
        tp=int(cm[i,i]); support=int(cm[i].sum()); predicted=int(cm[:,i].sum())
        precision=tp/predicted if predicted else 0.
        recall=tp/support if support else 0.
        per[name]={'precision':precision,'recall':recall,'f1':2*precision*recall/(precision+recall) if precision+recall else 0.,'support':support}
    return {'accuracy':float((y==p).mean()),'macro_precision':float(np.mean([v['precision'] for v in per.values()])),
            'macro_recall':float(np.mean([v['recall'] for v in per.values()])),
            'macro_f1':float(np.mean([v['f1'] for v in per.values()])),
            'coverage':float((p>=0).mean()),'per_class':per,'confusion_matrix':cm.tolist(),
            'confusion_columns':[*CLASSES,'inconclusive_or_ambiguous'],'count':len(y)}


def baseline(image):
    from backend.unified import score_image, decide
    from backend.general_detector import general_detector
    from backend.detector import detector
    from backend.probe_review import probe_review
    a,crops=score_image(image)
    general=[a['general_score']]; facial=[a['facial_score']] if a['facial_score'] is not None else []
    general.extend(c['score'] for c in probe_review(image.resize((224,224),Image.Resampling.BILINEAR),a['general_score'],general_detector.predict_many)['checks'])
    if crops:
        i=max(range(len(crops)),key=lambda i:a['faces'][i]['score'])
        other=max((f['score'] for j,f in enumerate(a['faces']) if j!=i),default=0)
        facial.extend(max(other,c['score']) for c in probe_review(crops[i],a['faces'][i]['score'],detector.predict_many)['checks'])
    blocked=[]
    if a['quality']['dark_fraction']>.8 or a['quality']['bright_fraction']>.8: blocked.append('Extreme exposure')
    if len(crops)<a['detected_faces']: blocked.append('Unassessed faces')
    d=decide(general,facial,blocked)
    pred=0 if d['verdict']=='REAL' else 1 if d['media_assessment']=='Likely AI-generated' else 2 if d['media_assessment']=='Likely edited facial deepfake' else -1
    # Forced label is a descriptive comparator only, not the deployed policy.
    forced=0 if max(a['general_score'],a['facial_score'] or 0)<.5 else 1 if a['general_score']>=(a['facial_score'] or 0) else 2
    return {'prediction':pred,'forced_prediction':forced,'decision':d,'general_scores':general,'facial_scores':facial}
