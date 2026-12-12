# Expanded FLUX.3 MXFP8 image calibration

Four prompts (portrait, city, handwriting, watercolor) and seeds 7, 42, 123 on each of RTX 5090 and RTX 6000D. BF16 and online MXFP8 use the same checkpoint, prompt and seed, 512 × 512, 16 steps, eager. The nightly container used the two production files from PR head bdbefeedca7e333c9adc58f3c61ef886e0a55ca3. RGB metrics were computed using TorchMetrics SSIM and PSNR with data_range=1; they measure differences from BF16, not absolute visual quality. See calibration JSON for prompts.

RTX 5090: SSIM 0.748–0.977, PSNR 17.02–31.73 dB. RTX 6000D: SSIM 0.697–0.976, PSNR 15.71–31.45 dB. The lowest-scoring pair is the watercolor lighthouse at seed 42 on both GPUs. No acceptance thresholds have been selected.
