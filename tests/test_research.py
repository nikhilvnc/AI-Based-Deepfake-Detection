import csv
import json
import numpy as np
import pytest
from PIL import Image
from backend.stability import probe_images
from backend.tracking import track_faces
from research.protocol import load_manifest, independent_groups
from research.reliability import fit, predict, cross_fit, FEATURE_SETS
from research.statistics import detection_metrics, risk_coverage, cluster_interval
from scripts.evaluate_research import evaluate


def test_probe_geometry_and_order():
    probes = probe_images(Image.new('RGB',(151,99),'red'))
    assert len(probes) == 4
    assert all(im.size == (151,99) for _,im in probes)
    assert [name for name,_ in probes][:2] == ['JPEG quality 75','JPEG quality 50']


def test_manifest_rejects_identity_leakage(tmp_path):
    for name,color in [('a','red'),('b','blue')]:
        Image.new('RGB',(64,64),color).save(tmp_path/f'{name}.png')
    manifest = tmp_path/'manifest.csv'
    manifest.write_text('path,label,split,source_id,identity_id,dataset,method,mask_path\na.png,real,train,a,person,fixture,real,\nb.png,fake,test,b,person,fixture,swap,',encoding='utf-8')
    with pytest.raises(ValueError,match='identity_id leakage'):
        load_manifest(manifest)


def test_identity_components_link_transitively():
    rows = [{'source_id':'a','identity_id':'x'}, {'source_id':'b','identity_id':'x|y'},
            {'source_id':'c','identity_id':'y'}, {'source_id':'d','identity_id':'z'}]
    groups = independent_groups(rows)
    assert groups[0] == groups[1] == groups[2]
    assert groups[3] != groups[0]


def test_statistics_ties_and_cluster_intervals():
    metrics = detection_metrics([0,1],[.5,.5])
    assert metrics['auroc'] == .5 and metrics['average_precision'] == .5
    assert metrics['brier'] == .25 and metrics['ece'] == 0
    assert all(p['risk'] == .5 for p in risk_coverage([0,1],[.8,.8]))
    assert cluster_interval([0,1],['same','same']) is None
    assert cluster_interval([0,1],['a','b']) == [0.,1.]


def test_reliability_crossfit_is_deterministic():
    x = np.arange(12).reshape(-1,1); y = (x[:,0] > 5).astype(int)
    a,model = cross_fit(x,y,np.arange(12))
    b,_ = cross_fit(x,y,np.arange(12))
    assert np.allclose(a,b) and np.isfinite(a).all()
    assert predict(model,[[11]])[0] > predict(model,[[0]])[0]
    with pytest.raises(ValueError):
        cross_fit(x,y,['same']*12)


def feature_fixture():
    rows = []
    for split in ('dev','calibration','test'):
        for i in range(12):
            score = [.1,.8,.3,.6,.7,.2][i%6]
            rows.append({'split':split,'source_id':f'{split}{i}','identity_id':'','sha256':f'{split}{i}',
                         'label':'fake' if i%2 else 'real','dataset':'fixture','score':score,'mean_score':score,
                         'features':{f:float(i%3) for f in FEATURE_SETS['evidence_stability']},'elapsed_seconds':.01})
    return {'checkpoint_sha256':'fixture','manifest_sha256':'fixture','findings':rows}


def test_test_labels_cannot_change_fitted_models_or_threshold():
    data = feature_fixture()
    first = evaluate(data)
    for row in data['findings']:
        if row['split'] == 'test':
            row['label'] = 'real' if row['label'] == 'fake' else 'fake'
    second = evaluate(data)
    assert first['calibrator'] == second['calibrator']
    assert first['threshold'] == second['threshold']
    for name in FEATURE_SETS:
        assert first['ablations'][name]['model'] == second['ablations'][name]['model']
    json.dumps(first,allow_nan=False)


def test_tracking_breaks_on_gaps_and_ambiguity():
    face = lambda x: {'box':[x,0,100,100],'score':.8}
    frames = [{'index':i,'timestamp':i,'faces':faces} for i,faces in enumerate([[face(0)],[face(2)],[],[face(2)],[face(3),face(4)]])]
    tracks = track_faces(frames)
    assert tracks[0]['sample_count'] == 2
    assert frames[3]['faces'][0]['track_id'] != frames[1]['faces'][0]['track_id']
    assert len(tracks) == 4


def test_cnn_training_step_has_classification_and_localization_gradients():
    import torch
    from research.model import EvidenceDetector
    torch.set_num_threads(2)
    model = EvidenceDetector('cnn')
    score,maps = model(torch.randn(2,3,224,224))
    assert score.shape == (2,) and maps.shape == (2,224,224)
    loss = score.square().mean() + maps.square().mean()
    loss.backward()
    assert model.classifier.weight.grad.abs().sum() > 0
    assert model.localizer.weight.grad.abs().sum() > 0
