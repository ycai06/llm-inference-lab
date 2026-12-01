# Does batch size change what a local LLM says?

On an RTX 5080, changing the prompt microbatch size from 1 to 8 changed the **fifth generated token** of a greedy answer from Qwen2.5-0.5B-Instruct IQ4_XS. Enabling the experimental batch invariance flag made all 32 generated token IDs agree across both sizes. At microbatch 8, median decode throughput fell from 732 to 382 tokens per second.

This study investigates [llama.cpp issue #28111](https://github.com/ggml-org/llama.cpp/issues/28111) using [draft PR #32081](https://github.com/ggml-org/llama.cpp/pull/32081). GPU kernels can add floating-point values in different orders when batch size changes. A small numerical difference can change greedy output when it alters which token has the highest score. The two tests below measure numerical differences and output differences independently. They do not isolate the specific kernel responsible for the model's first divergent token.

## Results on one desktop GPU

| Flag | Prompt microbatch | Median first token (ms) | Median decode (tokens/s) |
|---|---:|---:|---:|
| Off | 1 | 18.425 | 729.3 |
| Off | 8 | 5.566 | 732.3 |
| On | 1 | 42.004 | 382.4 |
| On | 8 | 7.937 | 382.3 |

The operator test compares batched matrix multiplication with serial one-column calls using the same input. With the flag off, all three matrix shapes passed at batch sizes 1 through 4 and failed at 5 and 8 (12/18 passed). With the flag on, all 18 passed. The local patch registers the original issue's IQ3_S and IQ4_XS cases with the draft's existing test harness. It changes only the test grid.

## Inspect the evidence on any computer

From this directory, run:

```sh
python3 report.py sample
```

The report checks the full operator matrix, finds the first differing token across microbatch sizes, and calculates medians from the [raw timing and token records](sample/model.csv). The [disabled](sample/kernel-off.log) and [enabled](sample/kernel-on.log) logs include the GPU identity and per-case outcomes.

## Reproduce on an RTX 5080

The original machine ran x86-64 Linux with NVIDIA driver 595.99.02, CUDA 13.2, and system GCC/G++ 15.2. Use a compatible driver, Git, curl, Bash, Python 3, GCC/G++ at /usr/bin, and micromamba on PATH. Allow several GB of disk space for the toolkit, upstream checkout, model and build.

```sh
./setup.sh
./build-local.sh
./run-study.sh
python3 report.py results
```

Setup fetches the exact upstream commit, applies the diagnostic patch, installs a project-local CUDA toolchain from the Linux package lock, and verifies the model's SHA-256 before use. The build targets SM120a. The runner writes the latest run under results/ and preserves the published sample separately.

## Measurement protocol

Each configuration starts a new process, loads the model with GPU layer offload, and runs one warm-up followed by three measured repetitions with fresh contexts. All runs use the same 20-token English prompt and take 32 greedy steps. First-token timing starts after loading and context setup and ends after the first CPU argmax. Decode throughput counts the remaining 31 steps. Token IDs are compared directly, including repeats within each configuration.

This pilot tests one prompt on a single desktop. The observed throughput difference applies to this build and workload. Configuration order was fixed, repeats share a process, and the GPU was also driving a desktop. For a broader estimate, interleave configurations across independent launches, include multiple prompt lengths and report variation. A separate profiler experiment would be needed to attribute the decode slowdown to a particular kernel.
