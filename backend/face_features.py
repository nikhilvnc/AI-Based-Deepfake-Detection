"""Conservative human landmarks and cat face regions; no invented landmarks."""
from pathlib import Path
import threading
import cv2
import numpy as np

MODEL_PATH = Path(__file__).resolve().parents[1] / 'models/face-features/yunet.onnx'
LOCK = threading.Lock()
NAMES = ['right_eye', 'left_eye', 'nose', 'right_mouth', 'left_mouth']


def overlap(a, b):
    x = max(a[0], b[0]); y = max(a[1], b[1])
    w = max(0, min(a[0]+a[2], b[0]+b[2])-x)
    h = max(0, min(a[1]+a[3], b[1]+b[3])-y)
    intersection = w*h
    return intersection / max(1, a[2]*a[3]+b[2]*b[3]-intersection)


def valid_landmarks(box, points):
    x,y,w,h = box
    if min(w,h) < 32 or not .45 < w/h < 1.8:
        return False
    if not np.isfinite(points).all():
        return False
    if any(not (x <= px <= x+w and y <= py <= y+h) for px,py in points):
        return False
    eyes = points[:2]; mouth = points[3:]
    distance = np.linalg.norm(eyes[0]-eyes[1])
    return bool(.15*w < distance < .85*w and eyes[:,1].mean() < mouth[:,1].mean()
                and eyes[:,1].mean()-.1*h < points[2,1] < mouth[:,1].mean()+.15*h)


def detect_subjects(image):
    if not MODEL_PATH.is_file():
        raise RuntimeError('Face landmark model is missing. Run scripts/download_face_features.py.')
    scale = min(1., 960/max(image.size))
    resized = image.resize((max(32, round(image.width*scale)), max(32, round(image.height*scale))))
    pixels = cv2.cvtColor(np.asarray(resized),cv2.COLOR_RGB2BGR)
    with LOCK:
        net = cv2.FaceDetectorYN.create(str(MODEL_PATH),'',resized.size,.9,.3,1000)
        _, detected = net.detect(pixels)
    humans = []
    for face in detected if detected is not None else []:
        x,y,w,h = map(float,face[:4]/scale)
        points = face[4:14].reshape(5,2)/scale
        if not valid_landmarks([x,y,w,h],points):
            continue
        left,top = max(0,round(x)),max(0,round(y))
        right,bottom = min(image.width,round(x+w)),min(image.height,round(y+h))
        if right <= left or bottom <= top:
            continue
        box = [left,top,right-left,bottom-top]
        margin = round(max(w,h)*.15)
        bounds = [max(0,left-margin),max(0,top-margin),min(image.width,right+margin),min(image.height,bottom+margin)]
        humans.append({'kind':'human','box':box, 'crop_box':bounds, 'crop':image.crop(bounds),
                       'landmarks':{name:[round(float(px),1),round(float(py),1)] for name,(px,py) in zip(NAMES,points)},
                       'detection_confidence':float(face[-1]), 'small_face':min(w,h)<96})
    humans.sort(key=lambda f:f['box'][2]*f['box'][3],reverse=True)
    # Only cats have a bundled animal face model. Require agreement of both
    # cascades and suppress overlaps with humans; never infer animal landmarks.
    gray = cv2.cvtColor(pixels,cv2.COLOR_BGR2GRAY)
    basic = cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_frontalcatface.xml')
    extended = cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_frontalcatface_extended.xml')
    first = basic.detectMultiScale(gray,1.1,8,minSize=(48,48))
    second = extended.detectMultiScale(gray,1.1,8,minSize=(48,48))
    cats = []
    for box in first:
        if not any(overlap(box,other) >= .5 for other in second):
            continue
        box = [round(int(v)/scale) for v in box]
        if any(overlap(box,human['box']) > .15 for human in humans):
            continue
        if any(overlap(box,cat['box']) > .3 for cat in cats):
            continue
        cats.append({'kind':'cat','box':box,'landmarks':{},'detection_method':'two-cascade agreement',
                     'note':'Cat face region only; facial landmarks are not estimated.'})
    return humans, cats[:4]
