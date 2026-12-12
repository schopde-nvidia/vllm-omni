# FLUX.3 single-prompt output batching experiment

RTX 5090, FLUX.3 Image Klein BF16, vLLM-Omni nightly image sha256:25178295e3f73d060492cbfdba365f36d335a4b1023c5b17e3bddf921ffdcaa4, eager, 512×512, 16 steps, seed 42. Prompt: “A photorealistic red fox sitting in a snowy forest at sunrise, soft golden light, detailed fur, cinematic composition.” Two warmup requests and six measured requests per batch size, sequential. Batch 1: median 0.714371 s; batch 2: 1.313850 s per request. This is 1.40 versus 1.52 images/s, or 8.8% higher throughput for the tested workload, at 84% higher request latency.

The candidate source overlay preceded commit 090c0b6cccaf1f6d5f48b4ff6ddd93595f785ce4 and differs from it in singleton-copy optimizations and a generator-list guard. The full candidate head was not benchmarked. Raw timings and outputs follow; weights and conversion are not included.
