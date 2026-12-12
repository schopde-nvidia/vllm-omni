import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
root=Path('/work/images')
rows=[]
for p in range(1,4):
 for seed in (7,42,123):
  a=Image.open(root/f'bf16-p{p}-s{seed}.png').convert('RGB')
  b=Image.open(root/f'mxfp8-p{p}-s{seed}.png').convert('RGB')
  assert a.size==b.size==(512,512)
  x=torch.from_numpy(np.asarray(a,dtype=np.float32)).permute(2,0,1).unsqueeze(0)/255
  y=torch.from_numpy(np.asarray(b,dtype=np.float32)).permute(2,0,1).unsqueeze(0)/255
  ssim=float(StructuralSimilarityIndexMeasure(data_range=1.0)(x,y).item())
  psnr=float(PeakSignalNoiseRatio(data_range=1.0)(x,y).item())
  rows.append({'prompt_number':p,'seed':seed,'ssim':ssim,'psnr_db':psnr})
print(json.dumps(rows,indent=2))
(root/'calibration-metrics.json').write_text(json.dumps(rows,indent=2)+'\n')
