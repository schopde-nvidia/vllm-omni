# RTX 6000D validation

FLUX.3 Image Klein, 512 × 512, 16 steps, eager execution, seed 42. BF16 and online MXFP8 were run sequentially with two warmups and eight timed requests each. Median latency: BF16 1.287279 s, MXFP8 0.798288 s. Model loading and weight conversion are excluded. This GPU has SM120; the container and code overlay match the RTX 5090 experiment described in the repository README. The full PR head was not installed. The three image pairs use the same prompts as the 512-pixel calibration.
