# CoordFlow

Code and scripts for the CoordFlow paper. They reproduce the evaluation on a single node with 4 GPUs on PCIe.

## Layout

| Directory | Contents |
|---|---|
| `coordflow/` | The library: link scheduler, copy-engine and NCCL backends, communication schedules |
| `integrations/vllm/`, `integrations/sglang/` | Patches for unmodified vLLM 0.23.0 and SGLang 0.5.18, with one launcher per scenario in `scripts/` |
| `integrations/baselines/` | Re-implementations of ThunderEP, VarioPath and Director |
| `reproduce/` | `prepare_data.sh`, one `run_*.sh` per experiment, `summarize.py` |

## 1. Requirements

- **GPUs:** 4 NVIDIA GPUs on PCIe, with peer access between every pair and no NVLink. The paper used 4× RTX 6000 Ada with PCIe Gen4.
- **Host memory:** about 512 GB of RAM.
- **Disk:** about 600 GB, for models and caches.
- **CUDA:** a CUDA 13 driver and `nvcc`.
- **Allocator setting:** don't set `expandable_segments:True` in `PYTORCH_CUDA_ALLOC_CONF`; it breaks CUDA IPC.

## 2. Install

vLLM and SGLang need different torch versions, so make two environments:

```bash
git clone https://github.com/desenSunUBW/CoordFlow.git && cd CoordFlow

# vLLM environment (S2, S4, S5)
conda create -y -n cf-vllm python=3.10 && conda activate cf-vllm
pip install vllm==0.23.0 cuda-python aiohttp && pip install -e .
export VLLM_BIN=$CONDA_PREFIX/bin

# SGLang environment (S1, S3)
conda create -y -n cf-sgl python=3.10 && conda activate cf-sgl
conda install -y -c nvidia cuda-nvcc=13.3 cuda-cudart-dev=13.3 cuda-cccl=13.3
pip install "sglang[diffusion]==0.5.18" aiohttp && pip install -e .
export SGL_BIN=$CONDA_PREFIX/bin
bash integrations/sglang/patches/apply.sh       # two HiCache fixes, needed for S3
```

## 3. Models and datasets

```bash
export HF_HOME=/data/hf OUT=/data/coordflow_results
for m in Qwen/Qwen3-30B-A3B allenai/OLMoE-1B-7B-0924 Qwen/Qwen3-32B \
         codellama/CodeLlama-34b-Instruct-hf black-forest-labs/FLUX.1-dev; do hf download $m; done
export FLUX_HF_HOME=$HF_HOME
export LTX_MODEL=/data/models/ltx-2.3   # directory name must contain "ltx-2.3"; contents below

export SHAREGPT=$OUT/datasets/ShareGPT_V3_unfiltered_cleaned_split.json
DOWNLOAD=1 bash reproduce/prepare_data.sh       # fetches LongBench, LooGLE and ShareGPT, then checks the checksums
```

FLUX.1-dev is gated: accept its license on Hugging Face before downloading.

`LTX_MODEL` holds the Lightricks LTX-2.3 files under these names:

- `ltx-2.3-22b-dev.safetensors`
- `ltx-2.3-22b-distilled-lora-384.safetensors`
- `ltx-2.3-spatial-upscaler-x2-1.1.safetensors`
- `gemma-3-12b/` (Gemma 3 12B instruction-tuned, gated)

The first LTX run needs network access (`OFFLINE=0`), because SGLang fetches the overlay `MickJ/LTX-2.3-overlay`.

## 4. Run

| Script | Experiment | Arguments (default: all) | Time |
|---|---|---|---|
| `reproduce/run_s1.sh` | S1: diffusion weight offloading (FLUX.1-dev, LTX-2.3) | `e2e` `ablation` | 3 h |
| `reproduce/run_s2.sh` | S2: MoE expert offloading | `qwen3` `olmoe` `e2e` `ablation` | 12 h |
| `reproduce/run_s3.sh` | S3: KV-cache reload | `qwen3` `codellama` `e2e` `ablation` | 10 h |
| `reproduce/run_s4.sh` | S4: EPLB expert rebalancing | `qwen3` `olmoe` `e2e` `ablation` | 5 h |
| `reproduce/run_s5.sh` | S5: MoE expert-parallel exchange | `qwen3` `olmoe` | 1 h |
| `reproduce/run_measure.sh` | Overhead measurements | | 5 h |

Times are wall-clock on the paper's machine.

```bash
DRY=1 bash reproduce/run_s5.sh olmoe                              # print the commands only
nohup setsid bash reproduce/run_s5.sh > $OUT/run_s5.txt 2>&1 &    # run in the background
python3 reproduce/summarize.py --out $OUT s5                      # tables (baseline / ours; > 1 means CoordFlow is faster)
```

Settings, as environment variables:

| Variable | Effect |
|---|---|
| `DRY=1` | Print the commands without running them. |
| `CALIBRATE=1` | Measure serving capacity on your machine and derive the request rates from it. **Use this on any machine other than the paper's.** For S3, instead set `S3_RATES_QWEN` and `S3_RATES_CODELLAMA` (see `reproduce/run_s3.sh`). |
| `WAIT_IDLE=0` | Don't wait for idle GPUs before each server starts. |
| `FREEZE=0` | Run from the checkout itself, not from a frozen copy under `$OUT/code/`. |

Results go to `$OUT/{diffusion,moe_offload,kv,eplb,moe_exchange,measure}/`. Each server log contains a line showing that CoordFlow's code actually ran, for example `[coordflow-vllm] mode=coordflow ... calls=N` in S5. Check that line before reading any number.

To run one configuration by hand, call a launcher directly:

```bash
integrations/vllm/scripts/moe_exchange.sh ours fixed       # ARM WORKLOAD
```

The header of each launcher lists its arms and variables. The launchers are `moe_exchange.sh`, `moe_offload.sh` and `eplb.sh` for vLLM, and `diffusion.sh` and `kv_sessions.sh` for SGLang.

## License

Apache-2.0
