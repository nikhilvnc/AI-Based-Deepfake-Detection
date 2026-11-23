"""Automatic image analysis and transparent, uncalibrated screening decisions."""
import math
import time
from PIL import Image

from backend.detector import detector, MODEL_ID, REVISION
from backend.general_detector import general_detector, MODEL_ID as GENERAL_ID, REVISION as GENERAL_REVISION
from backend.face_features import detect_subjects
from backend.media import quality_indicators
from backend.evidence import gradcam_evidence, jpeg
from backend.probe_review import probe_review

POLICY_VERSION = 'screening-consensus-015-085-v1'


def decide(general_values, facial_values=(), blocked=None):
    """A screening rule, NOT a calibrated authenticity classifier.

    A strong channel must remain >= .85 through all checked conditions for FAKE.
    REAL requires every applicable channel <= .15. Otherwise abstain.
    Confidence is raw support for the strongest binary signal, including when
    that signal is overridden by an inconclusive review decision.
    """
    channels = {'AI generation': list(general_values)}
    if facial_values:
        channels['facial manipulation'] = list(facial_values)
    if not channels['AI generation'] or any(not math.isfinite(v) or not 0<=v<=1 for c in channels.values() for v in c):
        raise ValueError('Finite probabilities from the whole-image detector are required')
    means = {name:sum(values)/len(values) for name,values in channels.items()}
    signal = max(means.values())
    stable_high = [name for name,values in channels.items() if min(values)>=.85]
    low = all(max(values)<=.15 for values in channels.values())
    reasons = list(blocked or [])
    if reasons:
        verdict,kind = 'INCONCLUSIVE','Undetermined'
        reason = reasons[0]
    elif stable_high:
        verdict = 'FAKE'
        if len(stable_high)>1:
            kind = 'AI-generated or edited deepfake'
            reason = 'Both whole-image and facial checks show a persistent synthetic signal; the exact creation method cannot be separated.'
        elif stable_high[0]=='AI generation':
            kind = 'Likely AI-generated'
            reason = 'The whole-image AI signal stays high across the checked versions of this media.'
        else:
            kind = 'Likely edited facial deepfake'
            reason = 'A human face shows a persistent manipulation signal in the checked versions.'
    elif low:
        verdict,kind = 'REAL','Likely camera-origin media'
        reason = 'All applicable checks show a consistently low synthetic signal. Ordinary edits and provenance are not verified.'
    else:
        verdict,kind = 'INCONCLUSIVE','Undetermined'
        reason = 'The signals are intermediate or change across checked conditions, so there is not enough consistent evidence for REAL or FAKE.'
    return {'verdict':verdict,'media_assessment':kind,'reason':reason,
            'confidence':max(signal,1-signal),'confidence_label':'FAKE' if signal>=.5 else 'REAL',
            'confidence_kind':'uncalibrated model support', 'calibrated':False,
            'confidence_note':('Support for the underlying binary model signal; not confidence in the INCONCLUSIVE decision.'
                               if verdict=='INCONCLUSIVE' else 'Raw model support, not a calibrated probability that the verdict is correct.'),
            'policy_version':POLICY_VERSION,'thresholds_validated':False,'channel_means':means}


def score_image(image):
    model_image = image.resize((224,224),Image.Resampling.BILINEAR)
    general_score = general_detector.predict_many([model_image])[0]
    humans,cats = detect_subjects(image)
    crops = [face['crop'] for face in humans[:4]]
    face_scores = detector.predict_many(crops) if crops else []
    faces = []
    for face,score in zip(humans[:4],face_scores):
        finding = {k:v for k,v in face.items() if k!='crop'}
        finding.update(score=score,quality=quality_indicators(face['crop'],face['box']))
        faces.append(finding)
    return {'width':image.width,'height':image.height,'general_score':general_score,
            'facial_score':max(face_scores) if face_scores else None,'faces':faces,
            'detected_faces':len(humans),
            'subjects':[{k:v for k,v in f.items() if k!='crop'} for f in humans[:4]]+cats,
            'animal_scope':'Cat face regions only. Human eyes, nose and mouth corners have measured landmarks; other animal species are not supported.',
            'quality':quality_indicators(model_image,[0,0,image.width,image.height])},crops


def finish_image(image, assessment, crops, progress=lambda stage:None):
    result = dict(assessment)
    result.update(media_type='image',analysis_mode='auto',device='cpu',model_id=GENERAL_ID,revision=GENERAL_REVISION,
                  models=[{'role':'whole image','id':GENERAL_ID,'revision':GENERAL_REVISION},
                          {'role':'human face','id':MODEL_ID,'revision':REVISION}],
                  score=max(assessment['general_score'],assessment['facial_score'] or 0),
                  aggregation='Screening combines applicable channel decisions; displayed risk is the strongest original channel score.',
                  limitations=['Verdicts use an uncalibrated screening rule, not a validated authenticity guarantee.',
                               'The likely media type is inferred from separate binary detectors, not a trained source-attribution model.',
                               'Grad-CAM shows model influence, not a verified manipulation mask.',
                               'Face detection may miss faces or produce false positives; it cannot establish whether a depicted person is real.'])
    assets = {}
    progress('Creating the image Grad-CAM heatmap')
    try:
        result['image_gradcam'], overlay = gradcam_evidence(image,general_detector,preserve_aspect=True)
        preview=image.copy();preview.thumbnail((1200,1200))
        assets[99]={'original':jpeg(preview),'gradcam':overlay}
    except Exception:
        result['image_gradcam']={'error':'Whole-image Grad-CAM is unavailable for this analysis.'}
    for index,(face,crop) in enumerate(zip(result['faces'],crops)):
        progress(f'Mapping facial evidence {index+1} of {len(crops)}')
        assets[index]={'original':jpeg(crop.resize((224,224),Image.Resampling.BILINEAR))}
        try:
            face['gradcam'],assets[index]['gradcam']=gradcam_evidence(crop,detector)
        except Exception:
            face['gradcam']={'error':'Grad-CAM is unavailable for this face.'}
    progress('Checking consistency under compression, resizing and blur')
    blocked=[]
    general_values=[result['general_score']]
    facial_values=[result['facial_score']] if result['facial_score'] is not None else []
    try:
        result['robustness']=probe_review(image.resize((224,224),Image.Resampling.BILINEAR),
                                         result['general_score'],general_detector.predict_many)
        result['robustness']['scope']='Whole image at 224 x 224 model resolution.'
        general_values.extend(check['score'] for check in result['robustness']['checks'])
        if crops:
            index=max(range(len(crops)),key=lambda i:result['faces'][i]['score'])
            other=max((f['score'] for i,f in enumerate(result['faces']) if i!=index),default=0)
            face_probe=probe_review(crops[index],result['faces'][index]['score'],detector.predict_many)
            result['face_robustness']={**face_probe,'face_index':index,'scope':'Highest-scoring human face; other face scores held fixed.'}
            facial_values.extend(max(other,check['score']) for check in face_probe['checks'])
    except Exception:
        blocked.append('Some consistency checks could not finish; the available signals are insufficient for a final verdict.')
        result['robustness_error']='Consistency checks incomplete.'
    q=result['quality']
    if q['dark_fraction']>.8 or q['bright_fraction']>.8:
        blocked.append('Most of the image is extremely dark or bright, leaving too little visible detail for a reliable screening decision.')
    if len(crops)<result['detected_faces']:
        blocked.append('Only the four largest human faces were checked; additional faces remain unassessed.')
    result.update(decide(general_values,facial_values,blocked))
    result['decision_inputs']={'general':general_values,'facial':facial_values,'blocked':blocked}
    result['observations']=[
        f"Whole-image AI signal: {result['general_score']*100:.1f}%.",
        f"{len(crops)} human face(s) analyzed; {len(result['subjects'])-len(crops)} cat face region(s) detected.",
        'Eye, nose and mouth markers come from detected human landmarks; no features are invented for missing faces.'
    ]
    if result['facial_score'] is not None:
        result['observations'].append(f"Highest human-face manipulation signal: {result['facial_score']*100:.1f}%.")
    if result.get('robustness'):
        result['observations'].append(f"Largest whole-image processing change: {result['robustness']['max_absolute_shift']*100:.1f} score points.")
    result['observations'].extend(blocked)
    return result,assets


def analyze_image(image,progress=lambda stage:None):
    started=time.perf_counter()
    progress('Examining the image and detecting facial features')
    assessment,crops=score_image(image)
    result,assets=finish_image(image,assessment,crops,progress)
    result['elapsed_seconds']=round(time.perf_counter()-started,2)
    return result,assets
