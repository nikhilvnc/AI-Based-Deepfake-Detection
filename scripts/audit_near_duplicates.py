"""Cross-partition 63-bit pHash candidate screen; never infers identity or edits splits."""
import csv
import json
from collections import Counter
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]/'output/research/generalization-audit-20261101'


def run():
    rows=list(csv.DictReader((ROOT/'image-audit.csv').open()))
    h=np.array([list(bytes.fromhex(r['phash'])) for r in rows],dtype=np.uint8)
    partitions=np.array([r['domain']+'/'+r['split'] for r in rows])
    lookup=np.array([i.bit_count() for i in range(256)],dtype=np.uint8)
    candidates=[];counts=Counter();total=0
    for start in range(0,len(rows),128):
        distance=lookup[np.bitwise_xor(h[start:start+128,None,:],h[None,:,:])].sum(2)
        mask=(distance<=4)&(partitions[start:start+128,None]!=partitions[None,:])
        for i,j in zip(*np.where(mask)):
            i+=start
            if i>=j:continue
            total+=1;counts[' / '.join(sorted([partitions[i],partitions[j]]))]+=1
            if len(candidates)<2000:
                candidates.append(dict(distance=int(distance[i-start,j]),first=rows[i],second=rows[j]))
    result=dict(threshold=4,hash_bits=63,images=len(rows),candidate_pairs=total,
        counts=dict(counts),candidates=candidates,candidates_truncated=total>len(candidates),
        limitation='Perceptual similarity candidates require visual/source review. Not proof of shared identity or content; no split edits made.')
    (ROOT/'near-duplicate-screen.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='candidates'},indent=2))


if __name__=='__main__':run()
