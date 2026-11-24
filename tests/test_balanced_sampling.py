from collections import Counter
import pytest
from research.balanced_sampling import balanced_epoch

def test_balanced_epoch_exposes_every_small_cell_and_preserves_rows():
    rows=[]
    for domain,size in [('large',7),('small',2)]:
        for label in ('real','fake'):
            rows.extend(dict(dataset=domain,label=label,sha256=f'{domain}-{label}-{i}',split='train') for i in range(size))
    ordered=balanced_epoch(rows,42,0)
    assert Counter((r['dataset'],r['label']) for r in ordered)=={('large','real'):7,('large','fake'):7,('small','real'):7,('small','fake'):7}
    assert {r['sha256'] for r in ordered}=={r['sha256'] for r in rows}
    assert ordered==balanced_epoch(rows,42,0)
    assert ordered!=balanced_epoch(rows,42,1)
    assert all(any(r is original for original in rows) for r in ordered)

def test_unbalanced_labels_are_rejected():
    with pytest.raises(ValueError,match='missing a class'):
        balanced_epoch([dict(dataset='a',label='fake',sha256='one')],42,0)

def test_face_crop_failure_is_explicit():
    from scripts.evaluate_hidf import crop_face
    from PIL import Image
    import io
    class NoFaces:
        def detectMultiScale(self,*args,**kwargs):return []
    stream=io.BytesIO();Image.new('RGB',(80,60),'white').save(stream,format='PNG')
    assert crop_face(stream.getvalue(),NoFaces()) is None
