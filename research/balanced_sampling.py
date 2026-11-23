"""Equal epoch exposure for each dataset/label cell without copying assets."""
import random
from collections import defaultdict

def balanced_epoch(rows,seed,epoch):
    cells=defaultdict(list)
    for row in rows:cells[(row['dataset'],row['label'])].append(row)
    for domain,_ in cells:
        if (domain,'real') not in cells or (domain,'fake') not in cells:raise ValueError('Domain missing a class')
    size=max(map(len,cells.values()));rng=random.Random(seed+1009*epoch);out=[]
    for key in sorted(cells):
        values=sorted(cells[key],key=lambda r:r['sha256']);selected=[]
        while len(selected)<size:
            part=values.copy();rng.shuffle(part);selected.extend(part[:size-len(selected)])
        out.extend(selected)
    rng.shuffle(out);return out
