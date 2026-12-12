# Expanded FLUX.3 MXFP8 calibration

The same RTX 5090, nightly image and modified model code as the parent evidence were used. Three prompts (fox, sailboat, fruit) were generated in BF16 and online MXFP8 at 512×512, 16 steps, eager mode, for each of seeds 7, 42 and 123. The two calibration JSON files record the full prompts and the generated file names. `calibration-metrics.json` records RGB SSIM and PSNR calculated with TorchMetrics 1.9.0 by `compute-calibration.py`, matching the metrics in the proposed evaluation.

SSIM spans 0.8558–0.9706 and PSNR spans 21.36–31.60 dB. These image similarity metrics do not measure prompt alignment or broad generative quality. This calibration is limited to one RTX 5090, one configuration, three prompts and three seeds; it does not select or validate a threshold for other devices or workloads.
