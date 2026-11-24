"""Synthetic plumbing check only. Output is NOT deepfake accuracy evidence."""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('tmp/research-smoke'))
    args = parser.parse_args()
    folder = args.output.resolve(); folder.mkdir(parents=True,exist_ok=True)
    rng = np.random.default_rng(42)
    rows = []
    for split in ('train','dev','calibration','test'):
        for i in range(6):
            name = f'{split}-{i}'
            image = rng.integers(20,220,(64,64,3),dtype=np.uint8)
            mask = np.zeros((64,64),np.uint8)
            if i%2:
                image[16:48,16:48] = 250; mask[16:48,16:48] = 255
            Image.fromarray(image).save(folder/f'{name}.png')
            Image.fromarray(mask).save(folder/f'{name}-mask.png')
            rows.append([f'{name}.png','fake' if i%2 else 'real',split,name,'','synthetic-plumbing-only',
                         'square' if i%2 else 'real',f'{name}-mask.png'])
    manifest = folder/'manifest.csv'
    with manifest.open('w',newline='',encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['path','label','split','source_id','identity_id','dataset','method','mask_path'])
        writer.writerows(rows)
    root = Path(__file__).resolve().parents[1]
    commands = [
        ['scripts/train_research.py',str(manifest),'--backbone','cnn','--epochs','1','--batch-size','2','--augment','--output',str(folder/'cnn.pt')],
        ['scripts/extract_research.py',str(manifest),'--checkpoint',str(folder/'cnn.pt'),'--output',str(folder/'features.json')],
        ['scripts/evaluate_research.py',str(folder/'features.json'),'--output',str(folder/'report.json')],
    ]
    for command in commands:
        subprocess.run([sys.executable,*command],cwd=root,check=True)
    result = json.loads((folder/'report.json').read_text())
    assert result['validated_for_deployment'] is False
    assert len(result['test_decisions']) == 6
    print('PASS: synthetic training, checkpoint reload, probes, calibration and evaluation. Not an accuracy benchmark.')


if __name__ == '__main__':
    main()
