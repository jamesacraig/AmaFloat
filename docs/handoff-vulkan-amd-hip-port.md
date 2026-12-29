# Handoff: Qwen4-35B-A3B on RX 7900 XTX — Vulkan Optimizations & HIP Port Plan

Written 2026-12-29. Base commit: upstream master `7382822` (`Consume --no-chat in the Qwen4 launcher (#46)`).
Target repo/fork for this work: `https://github.com/jamesacraig/AmaFloat` (branch `vulkan-qwen4-amd-perf`).

This document is a self-contained handoff so a fresh session can continue from the proposed HIP
feasibility work without re-deriving what was measured, what failed, or where the landmines are.

---

## 1. Executive summary

AmaFloat is a lossless BF16 weight compression codec and inference runtime. On AMD GPUs its only
GPU backend is the per-op Vulkan engine (the fast persistent megakernel is CUDA-only, `sm_75+`).

On Qwen4-35B-A3B (40 layers: 30 Gated DeltaNet + 10 QSA sparse attention; 256 routed experts top-8 +
shared expert; `hidden_size = 2048`, `moe_intermediate_size = 512`, `hc_count = 4`,
`hc_lowrank = 256`, `vocab_size = 248320`), the Vulkan engine on an RX 7900 XTX was measured at
**~6.1 tok/s decode and ~7.9 tok/s prefill**, with crashes at `--expert-vram` >= 14000.

Changes in this branch (uncommitted upstream, committed to fork branch `vulkan-qwen4-amd-perf`)
brought that to **~27.1 tok/s decode (4.4x)** and **~20–21 tok/s prefill on ~400-token prompts (2.6x)**,
load time down from ~110–160 s to ~75 s, with **bit-identical lossless weights and identical text
output** to the pre-optimization baseline. Model size is lossless BF16 (`--hz` Huffman-coded in VRAM
at ~73% of BF16 for experts).

It is still slower than quantized Q4 llama.cpp on this machine (~66 tok/s on ROCm), which is expected
given quantization + mature kernels, but it now beats llama.cpp ROCm BF16 (16.42 tok/s).

---

## 2. Hardware and software environment on this machine

| Component | Details |
| :--- | :--- |
| GPU 0 (main compute) | AMD Radeon RX 7900 XTX (Navi 31, `gfx1100`, PCI `45:00.0`, 24 GiB VRAM = 23.98 GiB usable). Kernel driver `amdgpu`. |
| Vulkan driver on 7900 XTX | Mesa **RADV 25.0.7-2+deb13u1** (`Mesa 25.0.7`), Vulkan API `1.4.305` (`vulkaninfo` device 0; device 1 is `llvmpipe`). |
| Resizable BAR | Enabled on 7900 XTX (BAR0 = 32 GiB window; PCIe link **16.0 GT/s ×16**, i.e. PCIe 4.0 x16). |
| GPU 1 (not usable for AmaFloat) | NVIDIA Tesla K40m (Kepler GK110BGL, `sm_35`, 11,441 MiB VRAM, PCI `0b:00.0`), proprietary NVIDIA driver **470.256.02** (CUDA 11.4 max). PCIe currently negotiated **2.5 GT/s ×4 (downgraded)** in `LnkSta` (LnkCap is 8 GT/s x16). No NVIDIA Vulkan ICD installed. |
| CPU / RAM | AMD Ryzen Threadripper 2920X (12 cores / 24 threads, Zen+, AVX2, no AVX512), **157 GiB RAM** (~141–145 GiB available idle). |
| CUDA toolkit | Not installed (`nvcc` absent). `libcudart.so.12` present but driver 470 caps CUDA at 11.4. |
| ROCm / HIP | **`hipcc` IS installed** at `/usr/bin/hipcc` (HIP `7.16.26385`, `InstalledDir: /opt/rocm/core-10.1`, clang 24). ROCm tree at `/opt/rocm` (also `core-10`); includes `/opt/rocm/include/hip/hip_runtime.h`, `hipify-perl` and `hipify-clang` in `/opt/rocm/bin`, `/opt/rocm/lib/libamdhip64.so.7` and `libhipblaslt.so`. **Note:** system `/lib/x86_64-linux-gnu/libamdhip64.so.5` (older Debian ROCm 5.x runtime) also exists. Any HIP spike must explicitly link `/opt/rocm` (`-L/opt/rocm/lib -lamdhip64` with rpath or `LD_LIBRARY_PATH=/opt/rocm/lib`) and first verify a hello-world kernel launch on `gfx1100` against the in-tree kernel `amdgpu` driver. |
| Rust | rustup `stable` toolchain updated during this session from 1.93.1 to **1.101.0** (repo requires `rust-version = "1.94"` because of candle-core 0.11.1). `/usr/bin/cargo` is a rustup proxy (`cargo +stable` works). |
| Shader compiler | `glslc` present at `/usr/bin/glslc` (Vulkan build only needs `glslc`; `spirv-cross` is only needed for Metal). |
| Python env | `/home/jamie/projects/amafloat/.venv` (Python 3.13.5, glibc 2.41) has `amafloat==0.3.0` (PyPI wheel bundling Vulkan binaries `amafloat-run`/`amafloat-serve`) and `huggingface_hub` (`hf` CLI with hf_xet). Download bandwidth from HF is ~110–115 MB/s (~1 Gbps line rate); `hf download ... --max-workers 8` works well. |
| Desktop on 7900 XTX | KDE/Plasma desktop + Steam/Firefox use ~2.2–2.5 GiB VRAM continuously on the 7900 XTX. Keep >= ~1.2 GiB VRAM free margin. |

`amafloat doctor` and `amafloat-run` print `VRAM: ? (free 11400 / 11441 MiB)` — **that number is wrong
on AMD**: `vram_mib()` in `amafloat-run.rs` shells out to `nvidia-smi` and prints the K40m's numbers.
Use `/sys/class/drm/card0/device/mem_info_vram_used` and `mem_info_gtt_used` (verify which DRM card
maps to `45:00.0` via `readlink /sys/class/drm/card*/device`; on this session it was `card0`) and the
banner's `MiB device` figure.

---

## 3. Repository, build, and run commands

Repo location on this machine: `/home/jamie/projects/amafloat/repo` (branch `vulkan-qwen4-amd-perf`).
Working directory root `/home/jamie/projects/amafloat` also holds `.venv/` and `models/`.

### Build (Vulkan only — compiles without CUDA or `nvcc`)

```bash
cd /home/jamie/projects/amafloat/repo
cargo +stable build --release -p amafloat-engine \
  --no-default-features --features vulkan \
  --bin amafloat-run --bin amafloat-serve
```

Notes:
- Incremental Rust-only release build takes ~43 s (thin LTO + codegen-units=1); shader changes trigger
  `ops.comp` SPIR-V recompilation (~1 min total); touching `vkq4.rs` lib code also recompiles both
  `amafloat-run` and `amafloat-serve` binaries (relink each separately if building both).
- Always use `set -o pipefail` when piping `cargo build` into `tail` — otherwise a failed compile exits
  0 via `tail` and runs a stale binary.

### Run Qwen4-35B-A3B on 7900 XTX (recommended flags)

```bash
M=/home/jamie/projects/amafloat/models/qwen4-35b-a3b-amaf

# CLI (~27.1 tok/s decode)
./target/release/amafloat-run \
  --model $M --weights $M --backend vulkan --hz \
  --expert-cache --expert-vram 16000 --ctx 4096 \
  --chat --ignore-eos --max-tokens 128 \
  --prompt "Explain why the sky is blue, then give three fun facts about physics."

# Per-component decode profile (newly enabled on Vulkan Qwen4)
./target/release/amafloat-run \
  --model $M --weights $M --backend vulkan --hz \
  --expert-cache --expert-vram 16000 --ctx 4096 \
  --profile --chat --prompt "Why is the sky blue?"

# Server (OpenAI /v1/chat/completions, Ollama /api/chat, Anthropic /v1/messages, /health, /metrics)
./target/release/amafloat-serve \
  --model $M --weights $M --backend vulkan --hz \
  --expert-cache --expert-vram 16000 --ctx 4096 \
  --host 127.0.0.1 --port 8080
```

Chat template behavior:
- `amafloat-run --chat` injects `<think></think>` for Qwen4 (thinking disabled → direct answer).
- `amafloat-serve` uses the model's Jinja `chat_template.jinja` with thinking ON by default. Pass
  `"chat_template_kwargs": {"enable_thinking": false}` in the JSON request for direct non-thinking
  answers (verified working; `"model"` must match `/v1/models` id, default `qwen4-35b-a3b-amaf`).

Useful env vars:
- `AMAF_VK_SPIN=0` — revert fence waits from default busy-poll spin back to sleeping `vkWaitForFences`.
- `AMAF_EC_SWAPS` (default 32), `AMAF_EC_DECAY` (default 0.95), `AMAF_EC_MARGIN` (default 0.5) — expert
  cache knobs (defaults are best among tested values; keep defaults).
- `AMAF_VK_U64=0` — disable 64-bit Huffman stream buffers (enabled by default on non-Intel AMD).
- `AMAF_VK_PREFILL=0` — disables batched prefill (token-by-token fallback, slower; not recommended).

---

## 4. Model files and benchmark binaries on disk (do not lose track of paths)

Under `/home/jamie/projects/amafloat/models/` (main NVMe, root filesystem has ~114 GB free after all downloads):

| Path | Size | What |
| :--- | ---: | :--- |
| `qwen4-35b-a3b-amaf/` | 72 GiB (33 `.amaf` shards) | Pre-compressed lossless BF16 checkpoint from HF `AmaLS367/Qwen4-35B-A3B-AmaFloat` (`hf download` 76.33 GB decimal). Pass both `--model` and `--weights` pointing to this dir (`--weights` accepts a directory of `.amaf` shards). |
| `qwen4-dflash2/` | 754 MiB (`model.safetensors`, ~0.79 GB) | DFlash 2 block-diffusion drafter from `RadixArk/Qwen4-35B-A3B-Dflash2` (5 layers, block 8). |
| `qwen3-0.6b-amaf/` | 982 MiB | `AmaLS367/Qwen3-0.6B-AmaFloat`, used as fast Vulkan smoke/regression test. |
| `qwen4-gguf-q4km/UD-Q4_K_M/` | 33 GiB (35.2 GB decimal, 2 shards) | `unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_M` (arch in llama.cpp: `qwen4exp 35B.A3B`, 56.38B params, 32.76 GiB model size). Used for llama.cpp control runs. |

On `/media/jamie/Spare` (NVMe ext4, root-owned mount point, but `/media/jamie/Spare/tmp` was created by
user `jamie` and is `drwxrwxrwx` with ~424 GB free on the drive):

- `/media/jamie/Spare/tmp/qwen4-bf16-gguf/BF16/` — BF16 GGUF from `unsloth/Qwen4-35B-A3B-GGUF`
  (`BF16/Qwen4-35B-A3B-BF16-0000{1,2,3}-of-00003.gguf`, 112.8 GB / 105.05 GiB total). Used for llama.cpp
  BF16 control runs. (Note: there is also an optional `engram/...` sidecar file in that HF repo that we
  did NOT download — the 3-shard BF16 GGUF is complete and loads cleanly.)

Other tools/models already on this machine (user's, do not modify):
- llama.cpp HIP build: `/home/jamie/projects/llama.cpp/build/bin/llama-bench` (also `/usr/local/bin/llama-bench`),
  version `1.1.1-dev (build 13013, commit 489b7443e)`, built with `GGML_HIP=ON`, `GGML_VULKAN=OFF`, ROCm
  gfx1100 support. Also `llama-cli`, `llama-server`, `ollama` at `/usr/local/bin/`.
- Strata model files in `/home/jamie/Strata-data/models/qwen4-35b-a3b/`:
  `Qwen4-35B-A3B-PLE-Q8_0.gguf` (21 GB) has custom architecture string **`strata-ple`** which stock
  llama.cpp **cannot load** (`unknown model architecture: 'strata-ple'`). Also `.strata` files
  (`Ultra`, `Balanced`, `MTP`, `Vision`) — Strata is the user's production MoE engine achieving
  60–100 tok/s on this machine.

---

## 5. Benchmark results (before vs. after)

### 5.1 Qwen4-35B-A3B on AmaFloat Vulkan (7900 XTX, `--hz` unless noted)

| Configuration | Load | Prefill | Decode | Notes |
| :--- | ---: | ---: | ---: | :--- |
| PyPI wheel 0.3.0 `--expert-cache --expert-vram 8000` (with `AMAF_VK_PREFILL=0`) | 159.6 s | 6.4 tok/s | **6.12 tok/s** | Baseline decode; clean output. |
| PyPI wheel 0.3.0 `--expert-cache --expert-vram 12000` (server) | 109.6 s | **7.9 tok/s** | **6.14–6.3 tok/s** | 410-token prompt took ~52 s prefill; identical ~6.1–6.3 decode at 8 and 12 GiB cache. |
| PyPI wheel static experts `--expert-vram 12000` (no `--expert-cache`) | — | 6.3 tok/s | 4.25 tok/s | |
| PyPI wheel `--spec` (prompt lookup, 12 GiB cache) | — | 8.3 tok/s | 5.67 tok/s | 1.20 tokens accepted per 4-token verify. |
| Master `7382822` Vulkan `--dflash` (10 GiB cache) | 103.4 s | 8.0 tok/s | 4.45 tok/s | 2.36 tokens per 4-token verify (53 verify steps). |
| PyPI wheel `--expert-vram` 14000 or 16000 | crashed at ~117–151 s during load | — | — | `context is lost ... guilty of a hard recovery` — single giant `copy_many` initial cache fill tripped GPU watchdog. Desktop never flickered. |
| **This branch** `--expert-cache --expert-vram 16000` (CLI, final validation) | **~77 s** (74–75 s other runs) | 13.9 tok/s (26-tok chat prompt) | **27.08 and 27.21 tok/s** (36.8 ms/token) | Exit 0; run1 vs run2 output **identical**, and identical to earlier baseline text. |
| **This branch** long prefill (~398 tokens with `--chat`) | — | **20.3 tok/s** (19.6 s) | 17.87 tok/s after prompt | Output was an accurate summary. Non-chat 388-token prompt measured 21.2–21.3 tok/s (18.2 s). |
| **This branch** `--expert-cache` (16 GiB cache) VRAM peak | — | — | — | `mem_info_vram_used` peak **~22.44–22.6 GiB** of 23.98 GiB total (includes desktop). Do not push `--expert-vram` much past 16000–16500 on this desktop. |
| **This branch** `--dflash` (10 GiB cache, same budget as baseline) | 103 s | 11.3 tok/s | **9.94 tok/s** | 2.36 tokens per verify — still much slower than plain 27 tok/s decode. |
| **This branch** `--spec` (16 GiB cache) | — | 14.1 tok/s | 14.99 tok/s | 1.20 tokens per verify — still slower than plain. |

Why `plain step` inside `--profile` can show ~59–66 ms while real non-profile runs show ~36.8 ms:
`profile_tokens` runs its timed `plain step` loop right after model load when n-gram PLE `.amaf` file
pages are cold in OS page cache (CPU `write_ple` block-decodes PLE rows from 33 shards). Once warm,
`write_ple` is ~0.3 ms. **Always use normal non-profile 128-token `amafloat-run` runs for headline tok/s.**

### 5.2 llama.cpp controls on the same machine and model (`llama-bench`, `-p 128 -n 64`)

Q4_K_M (`UD-Q4_K_M` GGUF) and BF16 (`BF16` GGUF), ROCm backend (`libggml-hip.so`):

| Engine / config | Decode `tg64` | Prefill `pp128` |
| :--- | ---: | ---: |
| llama.cpp Q4_K_M ROCm `-ngl 99 -fitt 3072` (3 GiB desktop margin, auto-fit) | **65.87 tok/s** | **1351.10 tok/s** |
| llama.cpp Q4_K_M CPU `-ngl 0 -t 12` | **10.85 tok/s** | 112.35 tok/s |
| llama.cpp Q4_K_M CPU `-ngl 0 -t 24` | **4.37 tok/s** (SMT contention hurts GEMV badly) | 94.91 tok/s |
| llama.cpp BF16 CPU `-ngl 0 -t 12` | **6.88 tok/s** | 53.49 tok/s |
| llama.cpp BF16 ROCm `-ngl 99 -fitt 3072` (auto-fit) | **16.42 tok/s** | 78.08 tok/s |
| llama.cpp BF16 ROCm `-ngl 99 -ncmoe 40` (all experts on CPU) | 13.79 tok/s | 64.90 tok/s |
| llama.cpp BF16 ROCm `-ngl 99 -ncmoe 32` (8/40 expert layers in VRAM) | 15.79 tok/s | 72.83 tok/s |

Reproduce ROCm llama-bench:
```bash
B=/home/jamie/projects/llama.cpp/build/bin/llama-bench
M=/home/jamie/projects/amafloat/models/qwen4-gguf-q4km/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
$B -m "$M" -ngl 99 -fitt 3072 -t 12 -p 128 -n 64 -r 1   # 65.87 tok/s
# For BF16: M=/media/jamie/Spare/tmp/qwen4-bf16-gguf/BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf
```
Note BF16 model is ~105 GiB and system RAM has ~120–145 GiB available; first run pages it from NVMe into
page cache, later runs mostly hit page cache. `-r 2` reports mean of 2 reps.

### 5.3 User's own baseline

User reports **60–100 tok/s** typical for Qwen4-35B-A3B on this machine using **Strata** or tuned
llama.cpp (both ROCm and Vulkan builds: on llama.cpp Vulkan decode typically matches ROCm decode,
prefill slower). Our work never ran Strata itself.

### 5.4 Standalone MoE kernel microbenchmark numbers (temporary harness, removed before commit)

A temporary `run_moe_bench` / `run_moe_slots_bench` binary was written and run to isolate `op_moe_hz`
without 110 s model loads, then removed from the final commit. Its measured numbers remain valid:

Shapes: `gate_up` (`N = 1024`, `K = 2048`) and `down` (`N = 2048`, `K = 512`), 256 experts, top-8, HZ `lb = 8`,
`rows = 4`, `R = 4`, `NT = 256`, `WPB = 8` warps/workgroup. 7900 XTX reports `cores = 96`, `vk.warps() = 2304`
(`vulkan.rs` `warps() = cores * 3 * WPB`).

- `moe.up` all experts in VRAM: **2.65 ms/token for all 40 layers (66.5 µs/layer)** at `u_up = 256` (flat for `u_up = 128..256`; `u_up = 64` gives 3.7 ms, `u_up = 32` gives 6.0 ms).
- `moe.up` all experts in host-visible RAM (`alloc_host` non-device-local): **66–76 ms/token (~1.66–1.9 ms/layer)**, essentially invariant to slice count `u` and workgroup count (`groups` 16 vs 384 identical) — a host-memory read latency/bandwidth signature, not compute.
- `moe.up` with fraction of expert pointers in VRAM slots vs host (uniform random selection):
  - 100% VRAM: **2.66 ms/token**
  - 85% VRAM (34/320 selections from host): **9.93 ms/token**
  - 50% VRAM: **31.4 ms/token**
  - 0% VRAM: **76.1 ms/token**
- Host routing `counts` `atomicAdd` (`p[2] != 0` vs `0` in `OP_MOE_UP`): **zero measurable difference** (~0.03 ms).
- `moe.down` all VRAM: best at `u_down = 128` (**0.92 ms/token**); `u_down = 512` ~1.1 ms. All host `moe.down`: ~9 ms/token.

**Critical takeaway from microbench vs. full model discrepancy earlier in the session:** microbench runs
the same graph 20 times back-to-back, so a fixed 15% host-miss set stays hot in the 96 MB GPU L2 cache
across repeats — flattering host-read numbers relative to real generation with changing routing.

---

## 6. What is in this commit (5 source files, ~440 lines delta)

All changes are in `repo/` (committed on branch `vulkan-qwen4-amd-perf`):

### 6.1 `crates/amafloat-engine/src/vkq4.rs`

1. **Slab-packed small device tables (`Mem`, `vkq4.rs:44–78`)** — **biggest single early win**.
   - Originally `Enc::rec` allocated `l.slice_off` (`mem.put`) and `l.lut` (`mem.u16s` → `mem.put`) as separate
     `vk.upload` calls per matrix: `256 experts × 2 matrices × 40 layers` = **~40,000 separate tiny Vulkan
     buffers / `VkDeviceMemory` allocations**, each with its own `vkAllocateMemory` + `one_shot` staging upload
     and fence at load (~41,000 allocations total including other matrices). This wrecked GPU page-table
     locality and made load take 100–160 s.
   - `Mem::put` now packs `!host && b.len() <= 4 MiB` into shared **32 MiB slab buffers** (256-byte aligned,
     stored in `self.slabs: Vec<(Buffer, Vec<u8>)>` keeping GPU `Buffer` and a CPU mirror `Vec<u8>`).
     GPU address `buf.addr + offset` is returned immediately; contents uploaded via `Mem::flush_slabs` (one
     `vk.write_at` per slab) called at the start of `VkQ4::build()`.
   - Large buffers (`> 4 MiB`) and `put_i` buffers (expert big host buffers, `tabs` tables) remain separate
     allocations. Effect: load time dropped to ~70–75 s and decode jumped from ~6.2 to ~18.9 tok/s immediately.

2. **Selective BF16 for small-row matrices under `--hz` (`Enc::mat` ~line 148, `hzm` in `build()`)**.
   - `hc.down` GEMVs are `N ≈ 264` rows × `K = 8192` cols. Non-split Huffman slices cover whole row groups
     (`G = N/4 = 66` max slices → `units.div_ceil(8)` = **9 workgroups = 72 warps on a 96-CU GPU**). Huffman decode
     has a serial per-lane bit-shift dependency chain, so 72 warps starve the GPU.
   - `Enc::mat` keeps matrices with `n < 512` in uncompressed BF16 (`mem.u16s`), recording their device pointer
     in `enc.bf_ws` (`RefCell<HashSet<u64>>`), copied to `VkQ4.bf_ws` before `Self` construction.
   - `hzm` closure in `build()` is now `hzw && a != 0 && !bf_ws.contains(&a)` and the `OP_GEMV` step arm uses
     `if hzm(op.w) { "op_gemv_hz" } else { "op_gemv" }` for BOTH kernel name and `units` slice count (previously
     kernel name used `if self.hz` — that would have run the Huffman kernel on a BF16 pointer!). `BodyOp.hz` for
     prefill already used `hzm(ops[i].w)`, so prefill automatically treats these as BF16 GEMM weights.
   - Cost: only ~100–300 MB extra VRAM. Lifted decode from **24.14 → 27.2 tok/s**, with identical output text.

3. **`u_up` / `u_down` rounded to multiples of `WPB = 8` and `MOE_DOWN` group count (`~lines 586, 742`)**.
   - `u_up`/`u_down` rounded up to multiple of 8 (clamped down to multiple-of-8 max `2*im/HZ_ROWS` = 256 and
     `h/HZ_ROWS` = 512, min 8).
   - `build()` `OP_MOE_DOWN` `units` now uses `nm = op.i1 + 1` (9 matrices: 8 experts + shared) matching
     `multi_gemv(k, k+1, ...)`. (For `MOE_UP` `nm = op.i1 = 8`.)
   - `MOE_UP` `spec` is `[op.k/8, 0, 0]` (256); `MOE_DOWN` `spec` is `[(op.i1+1)*op.k/8, 0, 0]` (576).

4. **Expert `HMat` tables (`gt`, `dt`, `tabs`) allocated host-visible mapped (`host = true`)**.
   - In `VkQ4::new` the four `gt`/`dt` `mem.put_i` calls changed from `false` to `true` for `host` argument.
   - Consequence: `ExpertCache` writes to them via `vk.write_many` hit the mapped-buffer branch (direct CPU
     `memcpy` into `b.map`), **skipping staging buffer allocation, `cmd_copy_buffer`, `one_shot` and fence wait
     entirely** (`vulkan.rs` `write_many` returns early when `staged.is_empty()`). Memory type is
     `HOST_VISIBLE | HOST_COHERENT` (`+ HOST_CACHED` now), so writes are coherent for GPU reads and covered by
     the `mb0` graph-start barrier (`HOST_WRITE` + `HOST` stage included in `record`).
   - GPU `multi_gemv` reads only 8 `HMat` records (`8 × 48 = 384 B`) per layer per token from `op.w` via buffer
     device address (`bda` is enabled on `alloc_host` because `STORAGE_BUFFER` is in its usage flags).

5. **`ExpertCache` rewritten with pipelined spare slots (`~lines 1540–1745`)** — modeled on CUDA's side-stream idea.
   - Struct invariants (important — preserve these if editing):
     - `self.slot[i]` always mirrors what GPU `HMat` tables currently point to for expert `i` (`Some(s)` = VRAM
       slot `s` in `self.slots`; `None` = host buffer). It is only updated in `settle` (or `apply_sync` at load)
       when new pointers are actually written to the tables.
     - `self.free_slots` contains **only slots not referenced by any GPU table and not being written by any
       in-flight DMA**. Initialized to `[0..nspare]` where `nspare = (nslots/64).clamp(16, 96).min(nslots/4)`
       (~56 slots at 16 GiB budget). Initial cache fill uses slots `[nspare..nslots]` (active slots) in
       **chunks of 512 slots** via `apply_sync` (one `copy_and_write` per chunk, GPU idle during load).
     - `l.recs` (`XLayer.recs`, `Vec<[[u64;6]; 2]>`) is **never mutated** — it permanently holds each expert's
       original host `HMat` records (`[st, off, lo, lut, sn, 0]`). Victim eviction records are simply
       `lv.recs[ev][0]` and `lv.recs[ev][1]` copied back into `lv.tabs` — zero pointer re-derivation needed.
   - `update(vk, keep)` flow (called from `after_token` after decode fence):
     1. `self.settle(vk, keep)?`: takes `self.pending` if any, waits on its `AsyncCopy` fence only if
        `!p.c.is_done()` (by now a whole decode ran, so almost never blocks), then `vk.write_many(&writes)`
        (pure mapped `memcpy`, no GPU submission), updates `self.slot[i]`, returns freed victim slots to
        `free_slots`.
     2. Reads `counts` from mapped host counters (`now - prev` delta), updates `score` with `decay`, `hits`,
        `reads` (same scoring formula as before).
     3. Picks up to `k = min(max_swaps, free_slots.len(), cand.len(), vict.len())` candidates (`slot.is_none()`,
        `score > 0`) and victims (`slot.is_some()`) via `select_nth_unstable_by`, filters pairs by
        `sc[c] > sc[v] + margin` (stops at first failure, same as original).
     4. Pops exactly `chosen.len()` spare slots from `free_slots` (`split_off`), builds host→spare-slot `copies`
        and the `writes` records to publish later, and submits via **`vk.copy_many_async(&copies)?`** (side queue,
        returns immediately with an `AsyncCopy` handle) storing `PendingSwap` in `self.pending`.
        Fallback if side queue is unavailable (`None` returned): synchronous `vk.copy_and_write` + immediate
        table writes and slot updates (works on any GPU/backend without side queue).
   - Because DMA writes only to *unused spare slots* while GPU decodes the next token from *active slots*,
     and table pointers are only switched after the DMA fence completes between decodes, there is **no race**
     and **placement never changes weight values** — verified by identical output text.
   - `impl Drop for VkQ4` drains `self.cache` pending DMA and sets `self.cache = None` before other fields
     drop; `AsyncCopy::drop` also waits on its fence before freeing command buffer and destroying fence.

6. **`profile_tokens` / `--profile` on Vulkan Qwen4 (`~line 1067`)**.
   - Prints average plain `step()` ms and a separate loop summing wall time of `write_ple + before_token`,
     `vk.submit(decode)` (`gpu submit`), and `after_token` (`cache.update`). Clean teardown (no extra graphs).

### 6.2 `crates/amafloat-gpu/src/vulkan.rs`

1. **Second queue on a separate queue family (`side_queue`, `side_pool`, `~lines 183–186, 360–425`)**.
   - RADV 7900 XTX exposes queue families: family 0 graphics+compute (`queueCount = 1`), **family 1 compute +
     transfer (`queueCount = 4`)**, plus video families. `Vulkan::new` finds `side_fi` = first family index
     `!= qfi` with `QueueFlags::COMPUTE` (family 1 on this machine), requests 1 extra queue in
     `DeviceCreateInfo` (`qci` vector of 1 or 2 entries), retrieves `device.get_device_queue(sf, 0)` and creates
     `side_pool` command pool for `sf` (destroyed in `Vulkan::drop` after `device_wait_idle`).
   - Fallback: if no second compute family exists (other GPUs/OS), `side_queue`/`side_pool` are `None` and
     `copy_many_async` returns `Ok(None)` (caller falls back to synchronous path).

2. **`AsyncCopy` + `Vulkan::copy_many_async` (`AsyncCopy` ~line 1056, `copy_many_async` ~line 1394)**.
   - Allocates a command buffer from `side_pool`, records a pre-barrier (`src SHADER_WRITE|TRANSFER_WRITE` →
     `dst TRANSFER_WRITE`), all non-empty `vkCmdCopyBuffer` slices, and a post-barrier (`src TRANSFER_WRITE` →
     `dst SHADER_READ|SHADER_WRITE|MEMORY_READ` to `ALL_COMMANDS`), ends cb, creates `VkFence`, submits on
     `side_queue` with that fence, and **returns immediately** with `AsyncCopy { cb, fence, pool, inner: Arc<Inner> }`.
   - Visibility on publish: host waits on `AsyncCopy` fence between decodes, then main-queue decode's `mb0`
     barrier at the start of `record()` has `src_access_mask(all)` (includes `TRANSFER_WRITE`) and `src_stage`
     `COMPUTE_SHADER | TRANSFER | HOST`, so cross-queue transfer writes are made visible to subsequent main
     queue shader reads. Verified clean over many runs with identical outputs.

3. **`Vulkan::copy_and_write` (~line 1352)** — fuses `copy_many` + `write_many` into a **single `one_shot`
   command buffer and fence wait** (used by `apply_sync` initial fill and non-side-queue fallback).

4. **`alloc_host` prefers `HOST_CACHED` for non-device-local host buffers (~line 560)**.
   - RADV memory types: type 2 (`0x06` = `HOST_VISIBLE|HOST_COHERENT` without `HOST_CACHED`) is index 2 and was
     being picked first by `pick(hv, dl)`; types 5/6 (`0x0e` = includes `HOST_CACHED`) are cached GTT.
   - Now `pick(hv | HOST_CACHED, dl).or_else(|| pick(hv, dl))` when `!device_local`. Alone this gave ~0.9 ms
     (~neutral), but it is cleaner for CPU writes and allows GPU L2 caching of host reads.

5. **`wait_fence` busy-poll default (`~line 660`)** — used by `submit` and `submit_wait` (`one_shot`).
   - Default on unless `AMAF_VK_SPIN=0` (`std::env::var("AMAF_VK_SPIN").map_or(true, |v| v != "0")`).
     Loop uses `d.get_fence_status(fence)` (`Ok(true)` return, `Ok(false)` `spin_loop`, `Err(e)` propagate).
   - Gain is small (~0.3–1% consistently).

### 6.3 `crates/amafloat-gpu/src/device.rs`

- `Gpu` wrappers `copy_and_write` and `copy_many_async` (converts `device::Buffer` to backend buffers via
  `d.pick(...)`, returns `Ok(None)` on non-Vulkan backends).
- Public `AsyncCopy` wrapper struct (`#[cfg(feature = "vulkan")]` wraps `vulkan::AsyncCopy`; `#[cfg(not(feature
  = "vulkan"))]` is a stub returning `is_done = true`, `wait = Ok(())` so `amafloat-engine` compiles in Metal-only
  builds too — `vkq4.rs` references `amafloat_gpu::device::AsyncCopy`).

### 6.4 `crates/amafloat-gpu/shaders/ops.comp`

1. `K_MOE` uses `shared uint lut[1 << LB];` (removed global-memory `lut_w` and `#define LUT(i) lut_w(i)` — now
   `hz_stream.glsl`'s default `#define LUT(i) lut[i]` applies to both `K_GEMV` and `K_MOE`).
2. `multi_gemv` (`#ifdef HZ` path): loops `base` in steps of `nw` (`base` = `gl_WorkGroupID.x * WPB + iter*nw`,
   always multiple of `WPB`), sets `j = base / U` (uniform across all 8 warps of the workgroup because
   **`U` is a multiple of 8** — **hard invariant from `vkq4.rs` rounding `u_up`/`u_down` to multiples of 8**),
   loads `hm` for matrix `j` (or shared expert `op.s[0]` when `j >= k`), stages that matrix's 256 u16 LUT
   entries into shared `lut` (`lut[i] = (e & 0xffu) | ((e << 16) & 0xff000000u)` — exact same bit layout as old
   `lut_w`), `barrier()`, runs `hz_slice(item % U, N, K)` only for threads where `item = base + w < nm*U`, then a
   trailing `barrier()` before the next loop step overwrites `lut`. Non-HZ (`#else`) `multi_gemv` path unchanged.
   - Note: alone, this shared-LUT change gave **0% speedup** — it is kept because it is clean and harmless
     and lets the shader run from LDS once memory layout was fixed, but **never break `U % WPB == 0`** without
     switching to CUDA-style per-warp shared LUTs (`q4.cuh` `lutw`).
3. Vectorized `stage_x()` `IN == IN_HCMIX` staging: replaced 16 scalar `ldbf` u16 loads per `c` per stream with
   `unpack8(RU4(op.x).v[j*kc + c], u)` and `unpack8(RU4(op.s[0]).v[j*kc + c], xn)` (`uvec4` 128-bit loads), keeping
   exact arithmetic `m[e] += bfr(bfr(sigm(u[e])) * xn[e])` (in ascending `j` order, accumulating in f32 `m[e]`)
   and final `m[e] = bfr(m[e] * op.f1)`. Output remained identical.

### 6.5 `crates/amafloat-engine/src/bin/amafloat-run.rs`

- `#[cfg(not(feature = "cuda"))] fn profile` now calls `m.profile_tokens(20)` when `r` is `Runner::VkQ4(m)`
  instead of bailing with `--profile needs the CUDA fast engine`.

---

## 7. Landmines, pitfalls, and debugging lessons (read before profiling!)

1. **`VkQ4::table` field is stale after `build()`!**
   `VkQ4::new` creates an initial `table` stored in `self.table`, but `build()` creates a **new local `table`**
   (`let table = self.vk.upload(&ops)?`), records `decode`/`prefill` with `table.addr`, and pushes `table` into
   `self.mem.keep` **without updating `self.table`**. Passing `self.table.addr` to anything causes reading a
   wrong/stale op table and a GPU context loss (`Error: queue submit / logical device has been lost`).
   Use the local `table.addr` inside `build()` (or update `self.table`).
2. **Do not group ops by label and run them out of model order** (e.g., all 40 `moe.up` ops back-to-back in
   sub-graphs). `OP_MOE_UP` computes `sel` inside the shader (`q4_route`) from router logits at `op.p[0]`
   (`b.proj`) — a shared scratch buffer overwritten by later ops. Running `moe.up` with stale/garbage `b.proj`
   yields garbage top-k indices (in `q4_route`, if logits are NaN `bi` can stay `0x7fffffff`!), dereferencing
   `op.w + sel*48` out of bounds → **GPU hard recovery / device lost**. Worse, running without proper routing
   produced misleading timings. Profile in **original execution order** (whole `decode` graph via
   `vk.submit(&[(decode, 1)])` wall time) or whole-graph A/B on contiguous steps.
3. **Vulkan per-op GPU timestamps (`vkCmdWriteTimestamp` around every step in one cb) inflate small-op times**.
   We measured a sum of ~78–88 ms of timestamps when the actual whole-graph `submit` took ~28–36 ms (timestamp
   stage `BOTTOM_OF_PIPE` after each barrier serializes/measures gaps and prevents overlap). Use whole-graph
   `vk.submit` wall timing (`min` of 5 runs of `submit(&[(g, 30)]) / 30`) for optimization decisions.
4. **Microbenchmark L2-cache warm bias**: running the same graph 20 times in one `submit` keeps fixed selected
   experts in L2 across repeats. For host-memory experiments either vary router inputs / working set > 96 MB
   or compare like-for-like with realistic random expert sets per submission.
5. **Environment knobs and shell gotchas**:
   - `env VAR=val` command must be used if values come from variables (`$VAR=val` produced by `$(...)` expansion
     is NOT parsed as an assignment prefix by bash — bash treats it as a command name).
   - `std::env::var_os(...).is_some()` treats `VAR=""` as present; check `v == "1"` when passing `0`/`1`.
6. **Exit code 139 on teardown** (seen on an intermediate tree when storing extra `Graph` sub-objects on
   `VkQ4`): `Graph::drop` calls `free_command_buffers(self.cmd_pool)` on a raw `cmd_pool` handle — if `Vulkan`
   outer struct drops before those graphs (dropping `self.pool` command pool first), it segfaults on exit after
   printing correct results. Avoid retaining extra `Graph` fields on `VkQ4`, or clear them in `Drop` before
   fields drop (our `Drop for VkQ4` handles `cache`; `self.prof` extra graphs were removed).
7. **`amafloat-run --engine candle` CPU reference cannot load `.amaf`**: `qwen4.rs` `W::data()` hits
   `unreachable!()` when `Bytes::Amaf` (`owned: None`). It only works on raw `.safetensors` BF16 checkpoints
   (~114 GB download) and is a slow reference — do not use it to benchmark `.amaf`.
8. **`AMAF_VK_PREFILL=0` was NOT needed for stability**: early runs 1 and server 1 crashed during load in
   `Vq4::new` (before banner print, which happens after `Vq4::new` in `runtime.rs:405`), in the initial
   `ExpertCache` bulk `copy_many` — never because of batched prefill. Keep batched prefill enabled.

---

## 8. Negative results (things tried that did NOT help — do not repeat blindly)

- **Shared-memory LUT in `K_MOE` alone**: `moe.up` stayed 77.1 ms (vs 77.0 ms baseline) before slab packing.
- **`HOST_CACHED` host allocation alone**: ~neutral on decode (19.22 vs 18.88 tok/s before pipelined cache).
- **Narrow compute-only barriers** (`COMPUTE_SHADER` stage, `SHADER_WRITE` → `SHADER_READ|SHADER_WRITE` access
  instead of including `TRANSFER` stages/access): **~0.5% difference** on both whole-graph and plain step.
  Removed before commit. Per-op barrier flags are not the bottleneck.
- **Fewer cache swaps per token (`AMAF_EC_SWAPS` = 8 or 2)**: `cache.update` time dropped (10.4 → 3.3 → 1.3 ms)
  but `gpu submit` jumped (36 → 65 → 83 ms) because hot-expert cache couldn't adapt, increasing host misses.
  `swaps=32` default is better.
- **Skipping cache updates on non-tick tokens (`AMAF_EC_EVERY = 4`) without scaling `k`**: same starvation effect
  (`gpu submit` 62–83 ms vs 36 ms). (CUDA scales `k` by `steps` when updating less often — see section 10.)
  The `AMAF_EC_EVERY`/`tick` experiment code was removed from final `ExpertCache` before commit.
- **Higher `AMAF_EC_MARGIN` (2, 4, 8) and `AMAF_EC_DECAY` (0.98, 0.99)**: all slower than defaults
  (16.9–21.5 tok/s vs 21.6 baseline at that stage; e.g. `DECAY=0.99, MARGIN=8, SWAPS=64` dropped to 16.90 tok/s).
- **`--spec` and `--dflash`**: both faster than before optimizations (9.94 tok/s vs 4.45 for DFlash), but still
  well below plain decode (27.1 tok/s) because verify/drafter passes add overhead and `moe` per-op cost
  scales with verify tokens in Vulkan (`VkSpec` / `verify_body` per-token rows). Plain decode wins on Vulkan.

---

## 9. Remaining bottlenecks after 27.1 tok/s

Measured warm `step()` breakdown (at `--expert-cache --expert-vram 16000` before selective BF16 gave the
final 36.8 ms; approximate shares now): total ~36.8 ms/token:

1. **GPU decode graph (~28–32 ms effective; ~35.9 ms measured via single-token `submit` before BF16-hc change)**:
   - Non-MoE ops (~428 of the 508 dispatches) accounted for **~17.7 ms** of whole-graph GPU time (measured by
     whole-graph A/B with `moe.up`/`moe.down` removed), MoE share ~10–18 ms depending on cache warmth.
   - `hc.down` (`N ≈ 264`, `K = 8192`, now BF16) is still only ~9 workgroups because BF16 `bf_group` also slices
     by row groups `G = N/4 = 66` — it got faster mainly by dropping the serial Huffman chain, but occupancy is
     still low. A split-K / column-parallel BF16 GEMV with a tiny reduction pass could parallelize across all
     96 CUs (changes summation order slightly, as AmaFloat already accepts vs CPU ref with `|Δlogit| ~0.5`).
   - 508 separate compute dispatches per token with barriers prevent cross-op overlap and flush L0 caches.
     Selective operator fusion (fusing HC norm/mix/small ops) or a persistent megakernel is the structural fix.
2. **Uncached expert reads + concurrent DMA on PCIe**:
   - Active routed experts per token: 320 experts × ~4.4 MB (`--hz`) = **~1.40 GB/token** (in BF16 that's ~2.0 GB;
     each expert has `1024×2048 + 2048×512 = 3.15M` params = 6.3 MB BF16).
   - With ~85–90% hit rate, ~12–15% (~40–50 expert reads = ~180–200 MB/token) still come from host RAM over PCIe.
   - Pipelined side-queue swap DMA (~100–140 MB/token host→VRAM) overlaps decode instead of serializing (that is
     why `after_token` dropped from 10.4 ms to ~0.2 ms and decode improved 21.6 → 24.1), but both share the same
     PCIe 4.0 x16 link (~25 GB/s theoretical, ~20–24 GB/s clean DMA). Overlapped DMA competes with host GEMV reads.
   - VRAM budget ceiling: 16 GiB expert cache is near the safe max on 24 GB with a desktop (~22.5 GiB peak total).
3. **Per-token host round-trip**:
   - Every token runs `write_ple(t)` on CPU (n-gram hash `p.ids(...)` + Huffman row decode `p.row(r)` from `.amaf`
     blocks in page cache → writes to mapped host `emb` buffers), then one `vk.submit` + fence wait, then
     `after_token`. Between fence completion and next submission the GPU pipeline drains (30 cbs in one
     submission measured 27.9 ms/token vs ~35.9 ms for single-token submits).
   - Eliminating CPU round-trips requires GPU-side PLE lookup + GPU-side expert cache selection (what the CUDA
     persistent megakernel does with its host mailbox).

Physical ceiling sanity check: L40S (32 GB VRAM, ~864 GB/s bandwidth, CUDA megakernel — README numbers)
gets **15.3–22.3 tok/s** on Qwen4 with static 24 GB expert budget and **57.1 tok/s** with `--expert-cache` at
~24 GB VRAM budget (89.8% hit). Our 7900 XTX Vulkan is already ahead of L40S static (27.1 vs 22.3), while
having only 16 GiB to spend on expert cache vs 24 GB on the 32 GB L40S. So hardware is **not** maxed out — the
remaining path to ~40–60+ tok/s lossless on 24 GB is megakernel/graph-level execution + better expert
prefetch/grouping, not micro-tuning Vulkan barriers.

---

## 10. Reference: how CUDA's implementation works (`fast_q4.rs` and `kernels/q4.cuh`)

Key pieces to mine for a HIP port (already written, CUDA):

1. **`ExpertCache` in `crates/amafloat-engine/src/fast_q4.rs` (~lines 937–1245)**:
   - Has `copies: bool` mode ("On CUDA each expert is kept once, in VRAM or host RAM"): spare pools
     `free_dev` / `free_host` (`SPARE = 64` spare slots in VRAM and host, `COPY_BATCH = 64` copies per event).
   - Two side CUDA streams `side` (host→device copies) and `back` (device→host evictions) forked from main
     `stream`. `start(Move)` issues `cuMemcpyHtoDAsync_v2` on `self.side` without blocking compute.
   - `pending: VecDeque<(Vec<Move>, CudaEvent)>`; `finish(stream)` checks `ev.try_is_complete()?` (non-blocking
     unless `AMAF_EC_BLOCK=1`) and only calls `point(stream, i)` (HtoD pointer writes ordered on main `stream`)
     once that batch's event is complete. `busy[i]` excludes in-flight experts from candidate/victim selection.
   - `update(stream, used, steps)` (`~line 1198`): called when GPU idle, after `steps` steps:
     - `score = score * decay.powi(steps) + used` (`used` = summed selections over those steps).
     - `k = max_swaps * steps.min(4).max(steps/4)` — **scales swap count with steps elapsed**! (Our failed
       `AMAF_EC_EVERY=4` test kept `k = max_swaps` — do not make that mistake in HIP.)
     - After batched prompt (`steps` = prompt tokens), loop calls `swap(k)` repeatedly in batches with
       `settle` between rounds to fill hot cache from prompt routing quickly.
2. **CUDA per-warp shared LUT in `kernels/q4.cuh` (`multi_gemv` ~lines 248–278)**:
   - `unsigned short* lutw` = per-warp buffer of 256 u16s in shared memory (`lutw + w * 256`); when `mp` changes
     for a warp, warp 0..31 lanes load LUT via `__ldg` and `__syncwarp()` (no CTA-wide `__syncthreads()` barrier).
     Each warp can process a different expert matrix with zero CTA synchronization in the item loop.
3. **Batched MoE prefill in `kernels/q4.cuh` (~lines 687+)**:
   - `pf_q4_route` (routes every prompt token) and `pf_q4_group` (builds slots and `(token, expert)` groupings
     so each expert's matrix is multiplied once across the tokens routed to it — grouped GEMM).
   - Vulkan `vkprefill.rs` (`~lines 365, 330–370`) instead dispatches `OP_MOE_UP`/`OP_MOE_DOWN` via
     `PStep::Grid { kernel: b.kernel, ... }` (grid Y = token index), running per-token `op_moe_hz` for every
     prompt token. That is why Vulkan Qwen4 prefill is ~20 tok/s (slower than decode ~27 tok/s): MoE weights
     are not shared across prompt tokens in a GEMM and per-token Huffman decode/`init_streams_at` work is
     repeated per token, plus per-prompt-token CPU `write_ple_at` before chunks.
4. **Megakernel vs `--no-mega` (`crates/amafloat-engine/src/runtime.rs` ~lines 575–579)**:
   - CUDA fast engine calls `m.enable_mega(...)` only when `!a.no_mega` (`--no-mega` flag field `no_mega` at
     `runtime.rs:114`). Per-op execution path is the default fallback when `enable_mega` is not called.
     Before planning a HIP per-op engine, inspect `fast_q4.rs` and `fast.rs` to confirm exactly how Qwen4
     records its per-op CUDA graph (search `cuda_graph` / `CudaGraph` / `graph` in `fast_q4.rs` and `fast/`).

---

## 11. Proposed next work: bounded HIP / ROCm feasibility plan

Goal: find out quickly and cheaply whether a HIP/ROCm engine on the 7900 XTX can beat this branch's
**27.1 tok/s decode / ~20.3 tok/s prefill** (lossless `--hz`) toward the CUDA-megakernel class (~40–60+ tok/s).

### Stage 0 — Verify HIP toolchain actually runs on this machine (~15 min)

There are **two HIP runtimes on disk**: `/opt/rocm` (`libamdhip64.so.7`, HIP 7.16, clang 24 under
`/opt/rocm/core-10.1`) and system `/lib/x86_64-linux-gnu/libamdhip64.so.5` (older distro ROCm).

Write a 20-line standalone `hip_test.cpp` that enumerates devices (`hipGetDeviceCount`, `hipGetDeviceProperties`
for `gfx1100`, checks `cooperativeLaunch` support flag on `hipDeviceProp_t`!), compiles with:
```bash
/opt/rocm/bin/hipcc -O3 --offload-arch=gfx1100 hip_test.cpp -o /tmp/hip_test \
  -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lamdhip64
/tmp/hip_test
```
- Confirm kernel runs on the RX 7900 XTX (not a segfault / HSA runtime mismatch with the in-tree kernel `amdgpu`
  driver). If `/usr/bin/hipcc` works out of the box with `--offload-arch=gfx1100`, use `/usr/bin/hipcc`
  consistently.
- Also check `cooperativeLaunch` and `maxGridSize` in the printed device properties — this tells us immediately
  whether a persistent megakernel via `hipLaunchCooperativeKernel` is even viable on this driver stack.

### Stage 1 — Standalone HIP MoE Huffman kernel microbenchmark (~1–3 hours, highest signal)

Compile a small standalone HIP `.cpp` microbenchmark with `hipcc` — **no Rust bindings, no model load**:
1. Port the Huffman GEMV slice kernel from `q4.cuh` (`hz_slice`, `hz_half`, `HzStream`, `hz_init`, `multi_gemv`
   with per-warp `lutw` shared LUT) to HIP. The CUDA kernel is mostly plain C++ (`unsigned`, `uint2`/`uint4`,
   `__shfl_xor_sync` → `__shfl_xor`, `__ldg`/`__ldcg`, `__syncwarp`); check for inline `asm volatile` PTX in
   `hz_half`/`dot8`/stream prefetch (inspect `common.cuh` and `q4.cuh` — CUDA often uses `__byte_perm` which maps
   to `__byte_perm` in HIP on AMD and funnel shifts). `hipify-perl` in `/opt/rocm/bin/hipify-perl` can do a
   first-pass mechanical translation, then hand-fix AMD intrinsics (`__funnelshift_r` on AMD maps to
   `__builtin_amdgcn_alignbyte` or `rocprim`/`hip` intrinsics — verify assembly with `-S` or `hipcc` output
   speed directly).
2. Also compile a HIP `hipcc` smoke benchmark of our existing Vulkan MoE shapes:
   - `moe.up` (`N = 1024, K = 2048`, 8 experts) and `moe.down` (`N = 2048, K = 512`, 8 experts + shared).
   - Measure (a) experts in device VRAM, (b) experts in **host pinned memory** allocated via `hipHostAlloc`
     with flags (`hipHostAllocMapped`, also test `hipHostAllocWriteCombined` and check whether ROCm exposes
     fine-grained host memory via `hipHostMalloc`/`hipMemAlloc` with fine-grain coherence on gfx1100 — AMD
     fine-grained memory allows GPU L2-coherent PCIe reads).
3. **Comparison targets to beat** (40 layers worth of `moe.up` per token equivalent):
   - Our Vulkan all-VRAM `moe.up`: **2.65 ms/token (66 µs/layer)**; `moe.up`+`moe.down` all VRAM ~3.6 ms/token.
   - Our Vulkan 85%-VRAM mix: `moe.up` **9.93 ms/token**; all-host `moe.up` **66–76 ms/token**.
   - If HIP `hipHostAlloc` fine-grained/coherent host GEMV reads + `hipcc` Huffman kernel beats the 85%-VRAM and
     host-read numbers by **2x+** (e.g. host reads much closer to PCIe DMA bandwidth than Vulkan GTT loads),
     a HIP backend has a strong case.

### Stage 2 — HIP per-op engine with `hipGraph` (medium scope, days — if Stage 1 is promising)

Mirror Vulkan `device::Gpu`/`Api` architecture (`amafloat-gpu/src/device.rs` currently has `vulkan`, `metal`,
`metal-emu` variants of `Imp`/`Api` — a HIP backend would be a substantial new backend):
- Per-op HIP `__global__` kernels (reusing `q4.cuh` non-megakernel logic — check `fast_q4.rs` per-op path
  used when `!no_mega` megakernel is disabled, and `decode.cu`/`op.cuh` for existing `__global__` per-op kernels).
- Capture the 508-op per-token sequence into a **`hipGraph` with `hipGraphInstantiate` and `hipGraphLaunch`** so
  per-token submission is one graph launch (note: Vulkan already records one command buffer per token, so
  hipGraph alone won't remove compute barriers — gains here come from better HIP kernels + host memory handling
  + removing Vulkan RADV overhead and using side-stream `hipMemcpyAsync` DMA).
- Side-stream expert cache directly porting `fast_q4.rs` `ExpertCache` (`hipStreamCreate` non-blocking side
  streams, `hipMemcpyHtoDAsync` from `hipHostAlloc` page-locked host buffers, `hipEventCreateWithFlags(...,
  hipEventDisableTiming)` + `hipEventQuery` for non-blocking `finish()` — near drop-in port of CUDA `cuMemcpy*` /
  `CudaEvent` logic already written in `fast_q4.rs`).
- Batched MoE prefill: port `pf_q4_route` + `pf_q4_group` grouped MoE logic + `hipblas` (or hipBLASLt, present at
  `/opt/rocm/lib/libhipblaslt.so`) for grouped GEMM instead of Vulkan's per-token `op_moe_hz` prefill.

### Stage 3 — HIP persistent megakernel (larger scope — only if Stage 0 confirms `cooperativeLaunch` and Stage 2 is working)

Port `mega.cu` (`enable_mega` path, `fast_q4.rs` megakernel table) to HIP with `hipLaunchCooperativeKernel`.
Expected benefits: eliminates 508 per-op barriers and per-token host fence/PLE round trips (PLE n-gram hashing
and expert lookups run on GPU inside kernel; expert copies on side streams). Risks on RDNA3 gfx1100: cooperative
grid sizing / occupancy limits (persistent kernel must fit 1 block per CU or known residency — Vulkan `cores`
= 96 CUs; megakernel grid/block dims tuned for NVIDIA SMs/warps must be retuned for RDNA3 wave32 and VGPR
budget), inline PTX intrinsics (`cp.async` or barriers) in `mega.cu`/`common.cuh` — inspect and count inline
`asm` occurrences first with `grep -c 'asm' crates/amafloat-engine/kernels/*.cu*`.

---

## 12. K40m / K40-only machine findings (from earlier in the session — reference appendix)

User also asked whether AmaFloat runs on Tesla K40m (`sm_35`, 11.2 GiB, on machines with only a K40). Findings:
- **AmaFloat GPU engines cannot run on K40**:
  - CUDA megakernel requires `sm_75+` and `crates/amafloat-engine/build.rs:55` hard-asserts `AMAF_PTX_ARCH >= 60`
    (`assert!(cap >= 60, ...)`). Kepler is `sm_35` (NVML confirmed compute capability 3.5).
  - Vulkan engine requires `shaderInt64`, subgroup >= 32, and for ops kernels `buffer_device_address`,
    `scalar_block_layout`, `storage_buffer16_bit_access` (`vulkan.rs:320–331`) and `GL_EXT_shader_16bit_storage`
    in `ops.comp`. Kepler lacks 16-bit storage and native BF16. On this machine K40m isn't even enumerated in
    `vulkaninfo` (proprietary nvidia 470 driver without Vulkan ICD; Mesa here is 25.0.7 and NVK Kepler support
    only arrived in Mesa 25.1+ requiring nouveau kernel driver).
  - On this machine K40m's PCIe link is negotiated at 2.5 GT/s x4 (~0.8–1 GB/s) — expert streaming over that is hopeless.
- **Useful on K40-only machines: CPU inference via llama.cpp** (ignore K40 GPU, or legacy CUDA 11.8 llama.cpp builds
  with `CMAKE_CUDA_ARCHITECTURES=35` override at best marginally offload shared weights — modern `ggml-cuda`
  defaults to `50-virtual` minimum and CUDA 12+ dropped Kepler).
  Measured pure CPU `llama-bench` on this Threadripper 2920X (`-ngl 0`): **10.85 tok/s decode / 112 tok/s prefill**
  on `UD-Q4_K_M` at `-t 12` (pin threads to physical cores — `-t 24` dropped decode to 4.37 tok/s), and **6.88 tok/s**
  on full BF16 at `-t 12`. Expect scaling with CPU memory bandwidth on other machines (needs ~33 GiB RAM for
  `UD-Q4_K_M`, so >=48–64 GB RAM or a smaller ~20 GB non-UD Q4_K_M for 32 GB RAM machines).

---

## 13. Validation checklist to re-run after any future changes

1. `cargo +stable test -p amafloat-core --lib` — 74 tests pass (codec untouched).
2. Build both Vulkan binaries (command in section 3).
3. Two identical Qwen4 runs with `--ignore-eos --max-tokens 128` at `--expert-vram 16000`:
   - Verify `exit=0` for both, ~27 tok/s decode (no regression from baseline changes), identical text between runs.
4. Check `git diff --check` clean and `git status --short` shows only intended files.
5. Confirm no leftover `amafloat-run`/`amafloat-serve` processes (`pgrep -af amafloat`) and GPU VRAM back to
   desktop baseline (~2.2–2.5 GiB in `/sys/class/drm/card0/device/mem_info_vram_used`).
