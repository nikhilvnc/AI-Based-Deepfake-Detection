import hashlib
import json
import io
import zipfile

import numpy as np
from PIL import Image

import pytest
from scripts.download_openforensics import parallel_download
from scripts.prepare_openforensics import crop_bounds, mask_for_crop, source_split, intersects, prepare


def test_mask_coordinates_and_real_face_exclusion():
    categories = {0:'real',1:'fake'}
    faces = [{'category_id':1,'segmentation':[[10,10,20,10,20,20,10,20]]},
             {'category_id':0,'segmentation':[[0,0,5,0,5,5]]}]
    mask = mask_for_crop((8,8,24,24),faces,categories)
    assert mask.size == (16,16)
    assert mask.getpixel((5,5)) == 255 and mask.getpixel((0,0)) == 0
    assert crop_bounds([0,0,10,10],(20,20)) == (0,0,12,12)
    assert intersects((0,0,12,12),[11,11,4,4])
    assert not intersects((0,0,12,12),[12,12,4,4])


def test_official_split_preservation():
    assert source_split('Train','sample.jpg') == 'train'
    assert source_split('Test-Dev','sample.jpg') == 'test'
    assert source_split('Val','sample.jpg') == source_split('Val','sample.jpg')
    assert {source_split('Val',f'{i}.jpg') for i in range(100)} == {'dev','calibration'}


def test_parallel_download_resumes_without_duplicate_storage(tmp_path,monkeypatch):
    payload = bytes(range(250))*100
    prefix = 1234
    (tmp_path/'test.zip.part').write_bytes(payload[:prefix])
    class Reply:
        status_code = 206
        def __init__(self,start,end):
            self.start,self.end = start,end
            self.headers = {'Content-Range':f'bytes {start}-{end}/{len(payload)}'}
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def raise_for_status(self): pass
        def iter_content(self,*args): yield payload[self.start:self.end+1]
    def get(url,headers,**kwargs):
        start,end = map(int,headers['Range'].removeprefix('bytes=').split('-'))
        assert start >= prefix
        return Reply(start,end)
    monkeypatch.setattr('scripts.download_openforensics.requests.get',get)
    parallel_download(tmp_path,'test.zip',len(payload),2_000_000,workers=3,block_size=1024)
    assert (tmp_path/'test.zip.part').read_bytes() == payload
    monkeypatch.setattr('scripts.download_openforensics.requests.get',lambda *a,**k:pytest.fail('Completed ranges should not be fetched'))
    parallel_download(tmp_path,'test.zip',len(payload),2_000_000,workers=3,block_size=1024)


def test_download_rejects_budget_before_preallocating(tmp_path):
    with pytest.raises(ValueError,match='budget'):
        parallel_download(tmp_path,'test.zip',10_000_000,1000)
    assert not (tmp_path/'test.zip.part').exists()


def test_prepare_archives_end_to_end(tmp_path):
    rng = np.random.default_rng(1)
    specs = [('Train','Train_part_5.zip',40),('Val','Val.zip',160),('Test-Dev','Test-Dev_part_2.zip',40)]
    for official,archive_name,count in specs:
        data = {'categories':[{'id':0,'name':'Real'},{'id':1,'name':'Fake'}],'images':[],'annotations':[]}
        with zipfile.ZipFile(tmp_path/archive_name,'w') as archive:
            for i in range(count):
                name = f'Images/{official}/{official}-{i}.png'
                buffer = io.BytesIO()
                Image.fromarray(rng.integers(0,255,(90,90,3),dtype=np.uint8)).save(buffer,'PNG')
                archive.writestr(name,buffer.getvalue())
                data['images'].append({'id':i,'file_name':name,'width':90,'height':90})
                data['annotations'].append({'id':i,'image_id':i,'category_id':i%2,'bbox':[10,10,68,68],
                                             'segmentation':[[10,10,78,10,78,78,10,78]],'iscrowd':0})
        (tmp_path/f'{official}_poly.json').write_text(json.dumps(data))
    prepare(tmp_path,dict.fromkeys(['train','dev','calibration','test'],20))
    result = json.loads((tmp_path/'prepared/summary.json').read_text())
    assert result['rows'] == 160
    assert all(n == 20 for n in result['counts'].values())
    from scripts.audit_prepared_dataset import audit
    assert audit(tmp_path)['status']=='passed'
    from research.protocol import load_manifest
    for row in load_manifest(tmp_path/'prepared/manifest.csv'):
        with Image.open(row['resolved_path']) as image, Image.open(row['resolved_mask']) as mask:
            assert image.size == mask.size
            assert bool(mask.getbbox()) == (row['label'] == 'fake')


def test_remote_zip_checks_member_crc_and_reuses_cache(tmp_path,monkeypatch):
    from research.remote_zip import RemoteZip
    source=io.BytesIO()
    content=b'actual compressed fixture'*100
    with zipfile.ZipFile(source,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('Val/example.jpg',content)
    payload=source.getvalue()
    def fetch(url,start,end,size):
        assert size==len(payload)
        return payload[start:end+1]
    monkeypatch.setattr('research.remote_zip.fetch_range',fetch)
    reader=RemoteZip('https://example.invalid/data.zip',len(payload),tmp_path)
    entry=reader.infolist()[0]
    assert reader.read(entry)==content
    monkeypatch.setattr('research.remote_zip.fetch_range',lambda *args:pytest.fail('Cache should avoid transfer'))
    assert reader.read(entry)==content
    next(tmp_path.glob('*.bin')).write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='CRC32'):
        reader.read(entry)
