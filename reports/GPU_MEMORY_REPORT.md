# CPU resource measurements; GPU validation pending

Actual torch 2.15.0+cpu; CUDA build=None; CUDA available=false.
Actual WSL allocation: 4 logical / 2 reported physical CPUs, RAM about 9.7 GiB.
No NVIDIA training GPU was available. Intel integrated graphics is not used for torch training.
No CUDA wheel was installed. CPU tests do not measure 8GB GPU memory.

Clean sequential 64px real-data 10-step runs:

| Intra threads | seconds/step | max observed RSS MiB |
|---:|---:|---:|
| 2 | 0.1238 | 503.1 |
| 4 | 0.1121 | 502.0 |
| 6 | 0.1790 | 499.9 |

Use four threads by these measurements; six oversubscribes the four visible logical CPUs.
Inter-op=1, OpenCV=1, OpenBLAS=1; DataLoader workers0, pin_memory false, FP32.
Budget: process-tree RSS <=3072MiB, system available >=1536MiB; per-step checks, bounded
steps/time, graceful SIGINT/SIGTERM at step boundary and final checkpoint. RSS is sampled,
not an operating-system high-water guarantee. Memory-guard behavior has unit coverage;
no deliberate system OOM or Windows/WSL configuration changes were performed.

128px Pilot: 0.1539s/step,
566.7MiB max observed RSS, 500 steps in
77.9s including end validation/checkpoints.
At the same dataset/model/config, 1,000 CPU steps would be about
154s of measured step work, plus overhead.
This is not a full 30K or GPU estimate. GPU memory and training time cannot be estimated from
these CPU measurements with confidence and are left UNMEASURED.

On teammate GPU use environments/install_gpu.sh with the driver-compatible official CUDA
wheel index, then .venv-gpu/bin/hcgan profile --device cuda --patch-size 128 (and 256),
with batch1/2/4. GPU profile defaults base32/max256, AMP on; CPU defaults base16/max128.
Record peak allocated/reserved VRAM; target <=7GiB. Global discriminator needs its own profile.
Local CUDA profile commands exited 2 with an actionable CUDA-unavailable error as expected.
