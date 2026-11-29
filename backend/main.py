import io
import logging
import threading
import time
import uuid
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from PIL import Image

from fastapi import FastAPI, HTTPException, UploadFile, Form, Query
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from backend.detector import MODEL_DIR, MODEL_ID, REVISION, detector
from backend.media import MAX_BYTES, InvalidMedia, decode_image, find_faces, quality_indicators
from backend.evidence import occlusion_evidence, gradcam_evidence
from backend.video import MAX_VIDEO_BYTES, inspect_video, sampled_frames, sample_indices
from backend.history import History, public_job
from backend.stability import check_stability
from backend.tracking import track_faces
from backend.version import APP_VERSION
from backend.general_detector import general_detector, MODEL_ID as GENERAL_MODEL_ID, REVISION as GENERAL_REVISION
from backend.probe_review import probe_review
from backend import unified
from backend.face_features import MODEL_PATH as FACE_FEATURE_MODEL
from backend.config import settings
from backend.security import SecurityMiddleware

ROOT = Path(__file__).resolve().parents[1]
jobs = {}
guard = threading.Lock()
worker = ThreadPoolExecutor(max_workers=1)
TTL_SECONDS = 3600
MAX_JOBS = 20
logger = logging.getLogger("veritrace")
UPLOADS = settings.data_dir / 'uploads'
store = History(settings.data_dir / 'history.sqlite3')


@asynccontextmanager
async def lifespan(app):
    global worker
    if getattr(worker, '_shutdown', False):
        worker = ThreadPoolExecutor(max_workers=1)
    store.recover_interrupted()
    if settings.production:
        from backend.model_integrity import verify_models
        verify_models()
        if not (ROOT/'frontend/dist/index.html').is_file():
            raise RuntimeError('Production requires a built frontend')
    # Single-process app: remove only our UUID-named temporary videos left by a crash.
    if UPLOADS.exists():
        for stale in UPLOADS.glob('veritrace-*.mp4'):
            try:
                uuid.UUID(stale.stem.removeprefix('veritrace-'))
            except ValueError:
                continue
            stale.unlink(missing_ok=True)
    yield
    worker.shutdown(wait=True)


app = FastAPI(title="VeriTrace analysis API", version=APP_VERSION, lifespan=lifespan,
              docs_url=None if settings.production else '/docs',
              redoc_url=None if settings.production else '/redoc',
              openapi_url=None if settings.production else '/openapi.json')


class UploadLimit:
    """Cap request bytes before multipart parsing can spool an unbounded upload."""
    def __init__(self, app):
        self.app = app
        self.active = 0

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)
        total = 0
        limit = (MAX_VIDEO_BYTES if scope['path'] == '/api/videos' else MAX_BYTES) + 64 * 1024
        from starlette.responses import JSONResponse
        headers = dict(scope.get('headers', []))
        try:
            size = int(headers.get(b'content-length', b'0'))
            if size < 0: raise ValueError()
        except ValueError:
            return await JSONResponse({'detail':'Invalid content length'}, status_code=400)(scope,receive,send)
        if size > limit:
            return await JSONResponse({'detail':'Upload exceeds the media size limit.'},status_code=413)(scope,receive,send)
        if self.active >= 2:
            return await JSONResponse({'detail':'Upload capacity is busy. Try again shortly.'},status_code=429,headers={'Retry-After':'10'})(scope,receive,send)
        async def bounded_receive():
            nonlocal total
            message = await receive()
            total += len(message.get("body", b""))
            if total > limit:
                # FastAPI turns unknown multipart parser exceptions into 400.
                # Preserve the actual size-limit status using its HTTP exception.
                raise HTTPException(413,'Upload exceeds the media size limit (images: 10 MB; videos: 50 MB).')
            return message
        self.active += 1
        try:
            await self.app(scope, bounded_receive, send)
        finally:
            self.active -= 1


app.add_middleware(UploadLimit)
app.add_middleware(SecurityMiddleware,settings=settings)


def cleanup():
    now = time.monotonic()
    for key in list(jobs):
        if jobs[key]["status"] in {"completed", "failed"} and now - jobs[key]["created_monotonic"] > TTL_SECONDS:
            del jobs[key]
    # Evict only disk-saved terminal jobs from RAM; their history is retained.
    for key in list(jobs):
        if len(jobs) < MAX_JOBS:
            break
        if jobs[key].get('saved') and jobs[key]['status'] in {'completed','failed'}:
            del jobs[key]


def update(job_id, **values):
    with guard:
        jobs[job_id].update(values)
        if values.get('status') in {'completed','failed'}:
            job = jobs[job_id]
            job.setdefault('id', job_id)
            job['app_version'] = APP_VERSION
            job['completed_at'] = datetime.now(timezone.utc).isoformat()
            try:
                store.save(job)
                job['saved'] = True
                job.pop('history_error', None)
            except Exception:
                logger.exception('Could not save history: %s',job_id)
                job['saved'] = False
                job['history_error'] = 'Could not save local history. Result remains available in this session; check disk space and server logs.'


def submit_job(job_id, function, *args):
    """Persist acceptance before dispatch, so restart cannot leave endless polling."""
    try:
        with guard:
            store.save(jobs[job_id])
        worker.submit(function, job_id, *args)
    except Exception as exc:
        with guard:
            jobs.pop(job_id, None)
        try:
            store.delete(job_id)
        except Exception:
            logger.exception('Could not clean rejected job %s', job_id)
        logger.exception('Could not submit analysis %s', job_id)
        raise HTTPException(503,'Analysis could not be queued. Check storage and service readiness.') from exc


def add_stability(job_id, result, faces):
    with guard:
        requested = jobs[job_id].get('options',{}).get('stability_check',False)
    if not requested or not result['faces']:
        return
    index = max(range(len(result['faces'])), key=lambda i:result['faces'][i]['score'])
    update(job_id,stage='Checking compression, resizing and blur sensitivity on one representative face')
    finding = result['faces'][index]
    try:
        result['stability'] = check_stability(faces[index]['crop'], finding['score'], finding.get('evidence',{}), detector.predict_many)
        result['stability']['face_index'] = index
        result['stability']['timestamp'] = result.get('representative_frame',{}).get('timestamp')
    except Exception:
        logger.exception('Stability check failed: %s',job_id)
        result['stability'] = {'error':'Optional stability check failed. Base analysis is still available.'}


def analyze(job_id, image):
    started = time.perf_counter()
    try:
        update(job_id, status="processing", stage="Detecting faces")
        faces = find_faces(image)
        evidence_images = {}
        result = {"media_type": "image", "width": image.width, "height": image.height, "faces": [], "detected_faces": len(faces),
                  "model_id": MODEL_ID, "revision": REVISION, "device": "cpu", "calibrated": False,
                  "limitations": ["Research baseline; performance on newer generators is unverified.",
                                  "Frontal-face detection may miss profiles, occlusions, or small faces.",
                                  "Model scores are not calibrated probabilities of authenticity."]}
        if not faces:
            result.update(verdict="Unsupported input", score=None, reason="No usable frontal face detected. Try a clear, front-facing portrait.")
        else:
            for i, face in enumerate(faces[:4]):
                update(job_id, stage=f"Running CPU detector: face {i+1} of {min(len(faces), 4)}")
                score = detector.predict(face["crop"])
                finding = {k: v for k, v in face.items() if k != "crop"} | {"score": score}
                finding["quality"] = quality_indicators(face["crop"], face["box"])
                update(job_id, stage=f"Explaining face {i+1}: testing 16 masked regions")
                try:
                    metadata, assets = occlusion_evidence(face["crop"], detector.predict_many)
                    finding["evidence"] = metadata
                    evidence_images[i] = assets
                except Exception:
                    logger.exception("Attribution failed for face %s in %s", i, job_id)
                    finding["evidence"] = {"error": "Attribution unavailable for this face. The detector score is still available."}
                try:
                    finding['gradcam'], heatmap = gradcam_evidence(face['crop'], detector)
                    evidence_images.setdefault(i, {})['gradcam'] = heatmap
                except Exception:
                    logger.exception('Grad-CAM unavailable for face %s', i)
                    finding['gradcam'] = {'error':'Grad-CAM unavailable for this face.'}
                result["faces"].append(finding)
            score = max(f["score"] for f in result["faces"])
            result.update(score=score, verdict="Inconclusive", reason="Scores and attribution are available. Verdict thresholds require validation on labeled development data.",
                          aggregation="Maximum fake-class score across up to four largest detected faces; not calibrated.")
            if len(faces) > 4:
                result["limitations"].append("Only the four largest detected faces were analyzed.")
        add_stability(job_id,result,faces[:4])
        if result['faces']:
            index = max(range(len(result['faces'])), key=lambda i: result['faces'][i]['score'])
            try:
                result['robustness'] = probe_review(faces[index]['crop'], result['faces'][index]['score'], detector.predict_many)
                result['robustness']['scope'] = f'Highest-scoring face ({index+1}); face crop fixed across probes.'
            except Exception:
                logger.exception('Score probes failed: %s', job_id)
                result['robustness'] = {'error': 'Processing sensitivity unavailable; base score is retained.'}
        result["elapsed_seconds"] = round(time.perf_counter() - started, 2)
        update(job_id, status="completed", stage="Analysis complete", result=result, evidence_images=evidence_images)
    except Exception:
        logger.exception("Analysis failed: %s", job_id)
        update(job_id, status="failed", stage="Analysis failed", error="Local model inference failed. Check the server log and run the model setup command.")


def analyze_general(job_id, image):
    started = time.perf_counter()
    try:
        update(job_id, status='processing', stage='Running whole-image AI detector')
        # Same canonical input for the score, perturbations and attribution.
        # Bound probe memory even when an accepted upload has 20 million pixels.
        model_image = image.resize((224, 224), resample=Image.Resampling.BILINEAR)
        score = general_detector.predict_many([model_image])[0]
        result = {'media_type': 'image', 'analysis_mode': 'general', 'width': image.width, 'height': image.height,
                  'faces': [], 'detected_faces': 0, 'score': score, 'verdict': 'Inconclusive', 'calibrated': False,
                  'model_id': GENERAL_MODEL_ID, 'revision': GENERAL_REVISION, 'device': 'cpu',
                  'reason': 'Whole-image AI-generation signal is available. This model has not been independently calibrated for your uploads.',
                  'aggregation': 'Whole-image AI-class softmax score, with the image resized to 224 x 224. No face is required.',
                  'limitations': ['Pretrained AI-image classifier; publisher reports include overfitting concerns.',
                                  'Unknown generators, screenshots, ordinary edits and compression can cause errors.',
                                  'AI-generation detection is distinct from detecting a localized face swap.',
                                  'Raw scores and processing stability are not calibrated authenticity probabilities.',
                                  'Probes operate on the resized 224 x 224 model input, not original-resolution social-platform exports.']}
        assets = {}
        update(job_id, stage='Building visual evidence across 16 image regions')
        try:
            result['image_evidence'], assets[0] = occlusion_evidence(model_image, general_detector.predict_many)
            result['image_evidence']['baseline'] = 'Per-channel mean RGB of resized whole image'
        except Exception:
            logger.exception('Whole-image evidence failed: %s', job_id)
            result['image_evidence'] = {'error': 'Visual attribution unavailable. The model score is still available.'}
        update(job_id, stage='Checking JPEG, resizing and blur response')
        try:
            result['robustness'] = probe_review(model_image, score, general_detector.predict_many,
                                                result['image_evidence'], jobs[job_id]['options']['stability_check'])
            result['robustness']['scope'] = 'Whole image, resized to the model input (224 x 224).'
        except Exception:
            logger.exception('Whole-image probes failed: %s', job_id)
            result['robustness'] = {'error': 'Processing sensitivity unavailable; base score is retained.'}
        result['elapsed_seconds'] = round(time.perf_counter()-started, 2)
        update(job_id, status='completed', stage='Analysis complete', result=result, evidence_images=assets)
    except Exception:
        logger.exception('Whole-image analysis failed: %s', job_id)
        update(job_id, status='failed', stage='Analysis failed', error='AI-image model inference failed. Check the local server log.')


@app.get("/api/health")
def health():
    required = ["config.json", "preprocessor_config.json", "model.safetensors"]
    return {"status": "ok", "version":APP_VERSION, "model_ready": all((MODEL_DIR / f).is_file() for f in required),
            "model_loaded": detector.model is not None, "model_id": MODEL_ID, "device": "cpu",
            "attribution": "Grad-CAM for automatic analysis; legacy occlusion reports retained", "thresholds_validated": False,
            "general_model_ready": general_detector.ready(), "general_model_id": GENERAL_MODEL_ID,
            "unified_ready": general_detector.ready() and FACE_FEATURE_MODEL.is_file() and all((MODEL_DIR/f).is_file() for f in required),
            "deployment_mode": 'hosted' if settings.production else 'local'}


@app.post("/api/analyses", status_code=202)
def create_analysis(file: UploadFile, stability_check: bool = Form(False), analysis_mode: str = Form('facial')):
    if analysis_mode not in {'general', 'facial', 'auto'}:
        file.file.close()
        raise HTTPException(422, 'Unknown analysis mode.')
    with guard:
        cleanup()
        if sum(j["status"] in {"queued", "processing"} for j in jobs.values()) >= 2:
            file.file.close()
            raise HTTPException(429, "CPU worker is busy. Wait for an analysis to finish.")
    try:
        content = file.file.read(MAX_BYTES + 1)
    finally:
        file.file.close()
    if len(content) > MAX_BYTES:
        raise HTTPException(413, "Image exceeds the 10 MB limit.")
    try:
        image = decode_image(content)
    except InvalidMedia as exc:
        raise HTTPException(415, str(exc)) from exc
    if analysis_mode == 'general' and not general_detector.ready():
        raise HTTPException(503, 'AI-image model is missing. Run scripts/download_general_model.py.')
    if analysis_mode == 'auto' and not health().get('unified_ready'):
        raise HTTPException(503, 'Automatic analysis models are not ready. Run the model setup commands.')
    if analysis_mode == 'facial' and not health()["model_ready"]:
        raise HTTPException(503, "Model files are missing. Run scripts/download_model.py before analyzing images.")
    preview = image.copy()
    preview.thumbnail((1400, 1400))
    buf = io.BytesIO()
    preview.save(buf, "JPEG", quality=85)
    job_id = str(uuid.uuid4())
    with guard:
        cleanup()
        if len(jobs) >= MAX_JOBS:
            raise HTTPException(429, "Analysis storage is full. Clear a completed analysis or wait for expiry.")
        if sum(j["status"] in {"queued", "processing"} for j in jobs.values()) >= 2:
            raise HTTPException(429, "CPU worker is busy. Wait for an analysis to finish.")
        jobs[job_id] = {"id": job_id, "filename": Path((file.filename or "image").replace("\\", "/")).name[:160],
                        "input_sha256": hashlib.sha256(content).hexdigest(), "options": {'stability_check':stability_check, 'analysis_mode':analysis_mode},
                        "status": "queued", "stage": "Waiting for CPU worker", "created_at": datetime.now(timezone.utc).isoformat(),
                        "created_monotonic": time.monotonic(), "preview": buf.getvalue()}
    submit_job(job_id, analyze_auto if analysis_mode == 'auto' else analyze_general if analysis_mode == 'general' else analyze, image)
    return {"id": job_id, "status": "queued"}


def analyze_auto(job_id,image):
    try:
        update(job_id,status='processing',stage='Examining image')
        result,assets=unified.analyze_image(image,lambda stage:update(job_id,stage=stage))
        update(job_id,status='completed',stage='Analysis complete',result=result,evidence_images=assets)
    except Exception:
        logger.exception('Automatic analysis failed: %s',job_id)
        update(job_id,status='failed',stage='Analysis failed',error='The image could not be analyzed. Check model readiness or try another image.')


@app.get('/api/research-summary')
def research_summary():
    path = ROOT / 'output/research/multimethod-20261102/results.json'
    if not path.is_file():
        snapshot = ROOT / 'docs/experiment-summary.json'
        if snapshot.is_file():
            try:
                return json.loads(snapshot.read_text(encoding='utf-8'))
            except (ValueError, OSError):
                pass
        return {'available': False}
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
        rows = []
        for name, values in [*data['internal_development'].items(), ('HiDF', data['hidf'])]:
            rows.append({'name': name, 'role': 'Separate-publisher evaluation' if name == 'HiDF' else 'Internal development',
                         **{k: values[k] for k in ('total', 'balanced_accuracy', 'auroc')},
                         'fake_recall': values['tp'] / (values['tp'] + values['fn'])})
        return {'available': True, 'rows': rows, 'experiment': 'multimethod-20261102',
                'conclusion': 'The trained candidate failed external acceptance criteria and is not used in the app. Separate-publisher evaluation does not resolve unknown pretraining or identity overlap.'}
    except (ValueError, KeyError, OSError, ZeroDivisionError):
        return {'available': False}


def frame_jpeg(image):
    image = image.copy()
    image.thumbnail((960, 960))
    buf = io.BytesIO()
    image.save(buf, "JPEG", quality=85)
    return buf.getvalue()


def analyze_video(job_id, path, info):
    started = time.perf_counter()
    try:
        update(job_id, status="processing", stage="Decoding video samples", progress=0)
        frames, images = [], {}
        representative, representative_faces, representative_index = None, [], None
        peak = -1
        detections = 0
        expected = len(sample_indices(info['total_frames']))
        for index, timestamp, timing, image in sampled_frames(path):
            update(job_id, stage=f"Analyzing video sample {len(frames)+1} of {expected}", progress=round(len(frames)/expected*85))
            found = find_faces(image)
            detections += len(found)
            findings = []
            for face in found[:4]:
                findings.append({k:v for k,v in face.items() if k != 'crop'} |
                                {"score": detector.predict(face['crop']), "quality": quality_indicators(face['crop'], face['box'])})
            score = max((f['score'] for f in findings), default=None)
            frames.append({"index": index, "timestamp": timestamp, "timestamp_source": timing,
                           "score": score, "faces": findings, "detected_faces": len(found),
                           "width": image.width, "height": image.height})
            images[index] = frame_jpeg(image)
            if score is not None and score > peak:
                peak, representative, representative_faces, representative_index = score, image.copy(), found[:4], len(frames)-1
        scored = [f['score'] for f in frames if f['score'] is not None]
        result = {"media_type": "video", **info, "frames": frames, "faces": [], "detected_faces": detections,
                  "sampled_frames": len(frames), "scored_frames": len(scored), "coverage": len(frames)/info['total_frames'],
                  "face_coverage": len(scored)/len(frames) if frames else 0,
                  "score": sum(scored)/len(scored) if scored else None, "peak_score": max(scored) if scored else None,
                  "model_id": MODEL_ID, "revision": REVISION, "device": "cpu", "calibrated": False,
                  "verdict": "Inconclusive" if scored else "Unsupported input",
                  "reason": "Video summary averages scored samples. Verdict thresholds require validation." if scored else "No usable frontal face was found in the sampled frames.",
                  "aggregation": "Mean of per-frame maximum fake scores over scored samples only; peak is shown separately.",
                  "limitations": ["Sparse sampling can miss brief manipulations between analyzed frames.",
                                  "Frames without a usable face are unscored, not treated as genuine.",
                                  "Up to four largest frontal faces per sample; face identities are not tracked across time.",
                                  "Audio is not analyzed. Video detection performance and confidence are unvalidated.",
                                  "Attribution is generated only for faces in the highest-scoring sampled frame."]}
        result['tracks'] = track_faces(frames)
        result['tracking_note'] = 'Adjacent-sample box overlap only, not biometric identity. Gaps and ambiguous crossings start new tracks; sparse sampling can cause incorrect associations.'
        result['limitations'][2] = result['tracking_note']
        assets = {}
        if representative is not None:
            best = frames[representative_index]
            result['representative_frame'] = {"index": best['index'], "timestamp": best['timestamp']}
            result['width'], result['height'] = representative.size
            for i, face in enumerate(representative_faces):
                finding = dict(best['faces'][i])
                update(job_id, stage=f"Explaining peak frame: face {i+1}", progress=90)
                try:
                    finding['evidence'], assets[i] = occlusion_evidence(face['crop'], detector.predict_many)
                except Exception:
                    logger.exception("Video attribution failed: %s", job_id)
                    finding['evidence'] = {"error": "Attribution unavailable; frame score is still available."}
                result['faces'].append(finding)
            update(job_id, preview=images[best['index']])
        add_stability(job_id,result,representative_faces)
        result['elapsed_seconds'] = round(time.perf_counter()-started, 2)
        update(job_id, status="completed", stage="Video analysis complete", progress=100,
               result=result, frame_images=images, evidence_images=assets)
    except InvalidMedia as exc:
        update(job_id, status="failed", stage="Video validation failed", error=str(exc))
    except Exception:
        logger.exception("Video analysis failed: %s", job_id)
        update(job_id, status="failed", stage="Video analysis failed", error="Video decoding or local inference failed. Check the server log or try a new MP4 export.")
    finally:
        path.unlink(missing_ok=True)


def analyze_video_auto(job_id,path,info):
    started=time.perf_counter()
    try:
        update(job_id,status='processing',stage='Sampling video frames',progress=0)
        frames,images,assessments=[],{},[]
        representative=None
        peak=-1
        expected=len(sample_indices(info['total_frames']))
        for index,timestamp,timing,image in sampled_frames(path):
            update(job_id,stage=f'Examining frame {len(frames)+1} of {expected}',progress=round(len(frames)/expected*75))
            assessment,crops=unified.score_image(image)
            score=max(assessment['general_score'],assessment['facial_score'] or 0)
            frames.append({'index':index,'timestamp':timestamp,'timestamp_source':timing,'score':score,
                           'general_score':assessment['general_score'],'facial_score':assessment['facial_score'],
                           'faces':assessment['faces'],'subjects':assessment['subjects'],
                           'detected_faces':assessment['detected_faces'],'width':image.width,'height':image.height})
            images[index]=frame_jpeg(image)
            assessments.append(assessment)
            if score>peak:
                peak=score
                representative=(image.copy(),assessment,crops,len(frames)-1)
        if representative is None:
            raise InvalidMedia('No video frames could be analyzed.')
        image,assessment,crops,position=representative
        result,assets=unified.finish_image(image,assessment,crops,lambda stage:update(job_id,stage=stage,progress=85))
        general_values=[f['general_score'] for f in frames]+result['decision_inputs']['general'][1:]
        facial_values=[f['facial_score'] for f in frames if f['facial_score'] is not None]+result['decision_inputs']['facial'][1:]
        blocked=list(result['decision_inputs']['blocked'])
        if any(a['quality']['dark_fraction']>.8 or a['quality']['bright_fraction']>.8 for a in assessments):
            blocked.append('Some sampled frames have too little visible detail to support a whole-video verdict.')
        if any(a['detected_faces']>4 for a in assessments):
            blocked.append('Some frames contain more human faces than were analyzed.')
        result.update(unified.decide(general_values,facial_values,blocked))
        result.update(media_type='video',**info,frames=frames,sampled_frames=len(frames),scored_frames=len(frames),
                      face_frames=sum(bool(f['faces']) for f in frames),coverage=len(frames)/info['total_frames'],
                      face_coverage=sum(bool(f['faces']) for f in frames)/len(frames),
                      peak_score=peak,score=sum(f['score'] for f in frames)/len(frames),
                      representative_frame={'index':frames[position]['index'],'timestamp':frames[position]['timestamp']},
                      aggregation='Mean of strongest channel scores over sampled frames. Screening checks all sampled channel outputs plus representative-frame probes; audio is not analyzed.',
                      elapsed_seconds=round(time.perf_counter()-started,2))
        result['decision_inputs']={'general':general_values,'facial':facial_values,'blocked':blocked}
        result['observations']=[f"{len(frames)} of {info['total_frames']} frames sampled; audio was not analyzed.",
                                f"{result['face_frames']} samples contained usable human faces.",
                                f"Facial landmarks and Grad-CAM below describe the representative sample at {frames[position]['timestamp']:.2f}s.",
                                'Short edits between sampled frames may be missed.',*blocked]
        result['limitations'].append('Sparse image-frame classification is not a trained temporal or audio deepfake detector.')
        update(job_id,status='completed',stage='Video analysis complete',progress=100,result=result,
               evidence_images=assets,frame_images=images,preview=images[frames[position]['index']])
    except Exception as exc:
        logger.exception('Automatic video analysis failed: %s',job_id)
        update(job_id,status='failed',stage='Analysis failed',error=str(exc) if isinstance(exc,InvalidMedia) else 'The video could not be analyzed. Try a different MP4 export.')
    finally:
        path.unlink(missing_ok=True)


@app.post('/api/videos', status_code=202)
def create_video(file: UploadFile, stability_check: bool = Form(False), analysis_mode: str = Form('facial')):
    path = None
    submitted = False
    try:
        if analysis_mode not in {'auto','facial'}:
            raise HTTPException(422,'Unknown video analysis mode.')
        with guard:
            cleanup()
            if len(jobs) >= MAX_JOBS or sum(j['status'] in {'queued','processing'} for j in jobs.values()) >= 2:
                raise HTTPException(429, "CPU queue or analysis storage is full. Clear a completed analysis or wait.")
        if Path(file.filename or '').suffix.lower() != '.mp4':
            raise HTTPException(415, "Video upload accepts MP4 only.")
        UPLOADS.mkdir(parents=True, exist_ok=True)
        job_id = str(uuid.uuid4())
        path = UPLOADS / f'veritrace-{job_id}.mp4'
        total = 0
        digest = hashlib.sha256()
        with path.open('xb') as output:
            while chunk := file.file.read(1024*1024):
                total += len(chunk)
                if total > MAX_VIDEO_BYTES:
                    raise HTTPException(413, "Video exceeds the 50 MB limit.")
                output.write(chunk)
                digest.update(chunk)
        try:
            info, first = inspect_video(path)
        except InvalidMedia as exc:
            raise HTTPException(415, str(exc)) from exc
        if not health()['model_ready']:
            raise HTTPException(503, "Model files are missing. Run scripts/download_model.py first.")
        if analysis_mode=='auto' and not health().get('unified_ready'):
            raise HTTPException(503,'Automatic analysis models are not ready.')
        with guard:
            if len(jobs) >= MAX_JOBS or sum(j['status'] in {'queued','processing'} for j in jobs.values()) >= 2:
                raise HTTPException(429, "CPU queue or analysis storage is full. Try again shortly.")
            jobs[job_id] = {"id": job_id, "media_type": "video", "filename": Path(file.filename.replace('\\','/')).name[:160],
                            "input_sha256": digest.hexdigest(), "options": {'stability_check':stability_check,'analysis_mode':analysis_mode},
                            "status": "queued", "stage": "Waiting for CPU worker", "progress": 0,
                            "created_at": datetime.now(timezone.utc).isoformat(), "created_monotonic": time.monotonic(),
                            "preview": frame_jpeg(first)}
        submit_job(job_id, analyze_video_auto if analysis_mode=='auto' else analyze_video, path, info)
        submitted = True
        return {"id": job_id, "status": "queued", "media_type": "video"}
    finally:
        file.file.close()
        if path is not None and not submitted:
            path.unlink(missing_ok=True)


def get_job(job_id, include_assets=True):
    with guard:
        cleanup()
        if job_id in jobs:
            return dict(jobs[job_id])
    try:
        saved = store.load(job_id, include_assets=include_assets)
    except Exception as exc:
        logger.exception('Could not read history')
        raise HTTPException(503,'Local history is unavailable. Check disk space and server logs.') from exc
    if saved is None:
        raise HTTPException(404, "Analysis not found or deleted.")
    return saved


@app.get("/api/analyses/{job_id}")
def read_analysis(job_id: str):
    return public_job(get_job(job_id, include_assets=False))


@app.get('/api/history')
def history(limit: int = Query(10,ge=1,le=50), offset: int = Query(0,ge=0)):
    try:
        return store.list(limit,offset)
    except Exception as exc:
        logger.exception('History listing failed')
        raise HTTPException(503,'Could not read local analysis history.') from exc


@app.get('/api/analyses/{job_id}/report.json')
def json_report(job_id: str):
    job = get_job(job_id, include_assets=False)
    if job['status'] not in {'completed','failed'}:
        raise HTTPException(409,'Wait for analysis to finish before exporting.')
    return Response(json.dumps(public_job(job),indent=2,ensure_ascii=False,allow_nan=False),media_type='application/json',
                    headers={'Content-Disposition':f'attachment; filename="veritrace-{job_id[:8]}.json"','Cache-Control':'no-store'})


@app.get('/api/analyses/{job_id}/report.pdf')
def pdf_report(job_id: str):
    job = get_job(job_id)
    if job['status'] not in {'completed','failed'}:
        raise HTTPException(409,'Wait for analysis to finish before exporting.')
    from backend.reports import build_report
    return Response(build_report(job),media_type='application/pdf',headers={
        'Content-Disposition':f'attachment; filename="veritrace-{job_id[:8]}.pdf"','Cache-Control':'no-store'})


@app.get("/api/analyses/{job_id}/preview")
def preview(job_id: str):
    image = get_asset(job_id,'preview')
    if image is None:
        raise HTTPException(404,'No preview is available for this analysis.')
    return Response(image, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/api/analyses/{job_id}/evidence/{face_index}/{view}")
def face_evidence(job_id: str, face_index: int, view: str):
    job = get_job(job_id, include_assets=False)
    if job["status"] != "completed":
        raise HTTPException(409, "Wait for analysis to complete.")
    asset = get_asset(job_id,f'evidence/{face_index}/{view}')
    if asset is None:
        raise HTTPException(404, "Evidence image unavailable.")
    return Response(asset, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get('/api/analyses/{job_id}/frames/{frame_index}')
def video_frame(job_id: str, frame_index: int):
    asset = get_asset(job_id,f'frame/{frame_index}')
    if asset is None:
        raise HTTPException(404, "Sampled frame unavailable or analysis not complete.")
    return Response(asset, media_type='image/jpeg', headers={'Cache-Control':'no-store'})


def get_asset(job_id, name):
    with guard:
        job=jobs.get(job_id)
        if job:
            parts=name.split('/')
            if name=='preview': return job.get('preview')
            if parts[0]=='frame': return job.get('frame_images',{}).get(int(parts[1]))
            if parts[0]=='evidence': return job.get('evidence_images',{}).get(int(parts[1]),{}).get(parts[2])
    try:
        return store.asset(job_id,name)
    except Exception as exc:
        logger.exception('Could not load analysis asset')
        raise HTTPException(503,'Analysis evidence is temporarily unavailable.') from exc


@app.delete("/api/analyses/{job_id}", status_code=204)
def delete_analysis(job_id: str):
    with guard:
        if job_id in jobs and jobs[job_id]["status"] in {"queued", "processing"}:
            raise HTTPException(409, "Wait for analysis to finish before clearing it.")
        try:
            removed = store.delete(job_id)
        except Exception as exc:
            raise HTTPException(503,'Could not delete saved analysis. Try again after checking local storage.') from exc
        if job_id not in jobs and not removed:
            raise HTTPException(404,'Analysis not found.')
        jobs.pop(job_id,None)
    return Response(status_code=204)


DIST = ROOT / "frontend" / "dist"
if (DIST/'assets').is_dir() and (DIST/'index.html').is_file():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/")
    def index():
        return FileResponse(DIST / "index.html")
