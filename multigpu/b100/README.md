# B100 FLUX.3 MXFP8 benchmark

One GPU from the B100 partition; PyTorch reported `NVIDIA Graphics Device`, compute capability 10.0. BF16 checkpoint black-forest-labs/flux-3-image-klein, 512×512, 16 steps, seed 42, eager; two warmups and eight sequential timed requests per variant. Timings exclude initialization. Nightly image `vllm/vllm-omni@sha256:25178295e3f73d060492cbfdba365f36d335a4b1023c5b17e3bddf921ffdcaa4` used two production files from PR head bdbefeed, unchanged in current head ec3567fa; the full PR checkout was not installed.

BF16 median 513.05 ms; MXFP8 median 834.83 ms (62.7% slower). Peak allocated memory was 18.66 versus 13.70 GiB. Initialization was 24.64 versus 229.64 s, including model load and any initialization-time JIT and tuning; cache state may affect this cold-start comparison. Raw timings and kernel-name counts are in the JSON. The three paired outputs use the fox, sailboat and fruit prompts from the earlier RTX tests.
