"""Isolated v2 pilot helpers; the historical training recipe is unchanged."""
import io
import random
import numpy as np
import torch
from PIL import Image,ImageFilter,ImageEnhance
from backend.stability import probe_images
from research.model import pixels
from torch.nn import functional as F


def augment(image,recipe,rng):
    if rng.random()>=.5:return image
    if recipe=='fixed':return rng.choice(probe_images(image))[1]
    if recipe!='mild':raise ValueError('Unknown augmentation recipe')
    choice=rng.randrange(5)
    if choice==0:
        buf=io.BytesIO();image.save(buf,'JPEG',quality=rng.randint(60,95))
        with Image.open(io.BytesIO(buf.getvalue())) as decoded:return decoded.convert('RGB')
    if choice==1:return image.filter(ImageFilter.GaussianBlur(rng.uniform(0,1)))
    if choice==2:
        factor=rng.uniform(.5,1)
        return image.resize((max(1,round(image.width*factor)),max(1,round(image.height*factor))),Image.Resampling.BILINEAR).resize(image.size,Image.Resampling.BILINEAR)
    if choice==3:
        sigma=rng.uniform(0,2)
        noise=np.random.default_rng(rng.getrandbits(64)).normal(0,sigma,(image.height,image.width,3))
        return Image.fromarray(np.clip(np.asarray(image,dtype=float)+noise,0,255).round().astype(np.uint8))
    return ImageEnhance.Contrast(ImageEnhance.Brightness(image).enhance(rng.uniform(.9,1.1))).enhance(rng.uniform(.9,1.1))


def epoch_rows(rows,seed,epoch):
    ordered=sorted(rows,key=lambda r:r['sha256'])
    random.Random(seed+1009*epoch).shuffle(ordered)
    return ordered


def batch_tensors(rows,recipe=None,rng=None):
    images=[];masks=[];known=[]
    for row in rows:
        with Image.open(row['resolved_path']) as image:image=image.convert('RGB')
        if recipe:image=augment(image,recipe,rng)
        images.append(pixels(image))
        mask=np.zeros((224,224),dtype=np.float32)
        if row['resolved_mask']:
            with Image.open(row['resolved_mask']) as source:
                if source.size!=image.size:raise ValueError('Mask/crop mismatch')
                if not np.isin(np.asarray(source),[0,255]).all():raise ValueError('Nonbinary mask')
                mask=(np.asarray(source.convert('L').resize((224,224),Image.Resampling.NEAREST))>127).astype(np.float32)
        masks.append(torch.from_numpy(mask));known.append(bool(row['resolved_mask']) or row['label']=='real')
    return torch.stack(images),torch.tensor([r['label']=='fake' for r in rows],dtype=torch.float32),torch.stack(masks),torch.tensor(known)


def joint_loss(logits,maps,labels,masks,known):
    classification=F.binary_cross_entropy_with_logits(logits,labels)
    bce=maps.sum()*0;dice=bce
    if known.any():
        target=masks[known];prediction=maps[known];prob=prediction.sigmoid()
        bce=F.binary_cross_entropy_with_logits(prediction,target)
        dice=1-((2*(prob*target).sum((1,2))+1)/(prob.sum((1,2))+target.sum((1,2))+1)).mean()
    return classification+bce+dice,{'classification':float(classification.detach()),'mask_bce':float(bce.detach()),'dice':float(dice.detach())}
