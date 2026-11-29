import unittest
from research.three_class import metrics


class ThreeClassMetricsTests(unittest.TestCase):
    def test_abstentions_are_not_discarded(self):
        m=metrics([0,1,2,2],[0,-1,1,2])
        self.assertEqual(m['accuracy'],.5)
        self.assertEqual(m['coverage'],.75)
        self.assertEqual(m['per_class']['ai_generated']['recall'],0)
        self.assertEqual(m['confusion_matrix'][1][3],1)

    def test_perfect(self):
        m=metrics([0,1,2],[0,1,2])
        self.assertEqual(m['macro_f1'],1.)

    def test_reject_invalid(self):
        for y,p in (([],[]),([0],[3]),([3],[0]),([0,1],[0])):
            with self.assertRaises(ValueError): metrics(y,p)


if __name__=='__main__': unittest.main()


def test_score_only_comparator_matches_application(monkeypatch):
    from PIL import Image
    from backend import unified, probe_review
    from research.three_class import baseline
    image=Image.new('RGB',(224,224),(80,100,120))
    monkeypatch.setattr(unified,'gradcam_evidence',lambda *a,**kw:({},b'preview'))
    def probes(image,score,predict_many):
        return {'checks':[{'score':score} for _ in range(4)],'max_absolute_shift':0.}
    monkeypatch.setattr(unified,'probe_review',probes)
    monkeypatch.setattr(probe_review,'probe_review',probes)
    for general,facial,dark in ((.02,.02,0),(.99,.02,0),(.02,.99,0),(.99,.99,0),(.5,.5,0),(.99,.02,1)):
        assessment={'general_score':general,'facial_score':facial,'faces':[{'score':facial}],
                    'detected_faces':1,'subjects':[{}],'quality':{'dark_fraction':dark,'bright_fraction':0},'width':224,'height':224}
        monkeypatch.setattr(unified,'score_image',lambda im:(assessment,[image]))
        expected,_=unified.finish_image(image,assessment,[image])
        actual=baseline(image)['decision']
        for key in ('verdict','media_assessment','confidence','channel_means'):
            assert actual[key]==expected[key]


def test_interrupted_download_retries_without_partial_bytes(monkeypatch):
    import requests
    from scripts import prepare_three_class as acquisition
    attempts=[]
    class Response:
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def raise_for_status(self): pass
        def iter_content(self,size):
            yield b'first'
            if len(attempts)==1: raise requests.exceptions.ChunkedEncodingError('interrupted')
            yield b'second'
    def get(*args,**kwargs):
        attempts.append(1)
        return Response()
    monkeypatch.setattr(acquisition.requests,'get',get)
    monkeypatch.setattr(acquisition.time,'sleep',lambda seconds:None)
    assert acquisition.fetch('https://example.test/image')==b'firstsecond'
    assert len(attempts)==2
