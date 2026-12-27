# %% [markdown]
# # 05 · MoE on a small GPU: 4-bit experts, CPU offload, and what each costs per token
#
# **Tier:** T1: one 16 GB T4 (free on Colab/Kaggle) or a 24 GB L4/RTX 4090. You run `vllm serve` with
# `--cpu-offload-gb` or a 4-bit checkpoint. The notebook reads the start-up log and measures the step.
# T0: the sizing arithmetic (**simulated**) and two start-up logs with the documented words of vLLM
# (**illustrative**). The two logs come from the sizing of this notebook, thus they agree with the sizing by
# construction.
#
# ![The memory of one 24 GB L4 for Qwen3-30B-A3B in bf16, FP8 and with 4.25-bit experts, and the budget of vLLM for the checkpoint that fits.](https://raw.githubusercontent.com/aniryou/full-stack-agentic-engineer/main/00-foundations/mixture-of-experts/figures/memory-on-one-l4.svg)
#
# *Figure from the topic primer, §7 on size and cost: only the bar with 4.25-bit experts ends inside the dashed box
# of the L4. The zoomed bar shows the budget that `kv_room` computes in Exercise 5.2. The primer keeps the non-expert
# weights in bf16, thus its KV room is smaller than the all-INT4 estimate of this notebook.*
#
# ## The one-minute version
#
# * The **total** number of parameters sets the memory size. OLMoE-1B-7B runs 1.3 B parameters per
#   token. But all 6.9 B (13.8 GB in 16-bit) must stay resident. On a 16 GB T4, these weights leave no KV cache.
# * **4-bit experts** (GPTQ/AWQ INT4, or MXFP4 in gpt-oss) decrease the bytes of the experts by ~3.8x, with no
#   PCIe traffic. They have an accuracy cost, and you measure it. They work only where kernels exist. The MXFP4
#   path of vLLM needs compute capability 8.0 and bf16. A T4 does not have them.
# * **vLLM UVA offload** (`--cpu-offload-gb N --cpu-offload-params experts`) keeps $N$ GiB in pinned CPU
#   memory. It reads these bytes over PCIe **in every forward pass**, and the experts that the router
#   selects do not change this. Thus its cost per step is constant, and the batch amortises it.
# * **llama.cpp `--n-cpu-moe`** keeps the experts in CPU RAM. In small-batch decode, it *computes them
#   on the CPU* and reads only the touched experts, thus it is low-cost for one user. As the batch
#   increases, the CPU FLOP/s set the limit of this path. For large prompt batches, it copies those
#   weights to the GPU by default (`--op-offload`). The flag `--no-op-offload` keeps the work on the
#   CPU. We read this default and the two flags from `common/arg.cpp`, verify.
# * The memory that stays after the weights is KV cache. MoE did not make it smaller.
#
# The concepts are in the primer ([`PRIMER.md`](../../PRIMER.md)):
#
# * §6 "Running MoE on GPUs" (expert offloading, quantized experts).
# * §7 "Sizing and cost".
# * §8 "In a design review: failure modes" (MoE on one 24 GB GPU, quantization of experts).
#
# Quantization in depth is in the [quantization primer](../../../../04-inference-engine/quantization/PRIMER.md):
#
# * §2 "Number formats" (INT4, MXFP4).
# * §5 "Weight-and-activation quantization" (why routers stay 16-bit).
# * §8 "Measuring the accuracy you pay" (calibration of rarely routed experts).

# %%
import os
from pathlib import Path
import numpy as np
from moelab import configs, env, hooks, offload, stream

print(env.describe())
names = {"T4": "T4", "L4": "L4", "4090": "RTX4090", "A100": "A100-80GB", "H100": "H100-80GB"}
GPU = next((configs.gpu(v) for g in env.gpus() for k, v in names.items() if k in g), configs.gpu("T4"))
print(f"sizing for: {GPU.name} ({GPU.memory_gib:g} GiB, compute capability {GPU.compute_capability}, "
      f"bf16 {'yes' if GPU.bf16 else 'no'}, PCIe ~{GPU.pcie_gbs:g} GB/s (verify))")
MOES = ["granite-1b-a400m", "granite-3b-a800m", "olmoe-1b-7b", "qwen1.5-moe-a2.7b", "qwen3-30b-a3b", "gpt-oss-20b"]

# %% [markdown]
# ## Worked example: what fits, at vLLM's defaults
#
# `offload.fit` calculates KV room = `0.92 × memory − overhead − weights`. The overhead is 1.5 GiB, for
# activations and CUDA graphs. This value is an estimate. The start-up log measures it (see "Worked example:
# read the start-up log"). The sequences have 4K tokens. "Fits" means room for at least one full-length
# sequence of KV.

# %%
for key in MOES:
    m = configs.get(key)
    for gname in ("T4", "L4"):
        gg = configs.gpu(gname)
        for scheme in (("mxfp4",) if m.native == "mxfp4" else ("bf16" if gg.bf16 else "fp16", "int4")):
            print(offload.fit(m, gg, scheme).line())

# %% [markdown]
# ## Exercise 5.1 — the bytes of a quantized MoE checkpoint
#
# Write `weights_gb(model, rest_bits, expert_bits)`. It returns the weights in GB ($10^9$ bytes):
#
# * The matmul weights of the routed experts (`layers × n_experts × expert_matmul_params()`) at `expert_bits`.
# * The embeddings (and the LM head, `embedding_params()`), always at 16 bits.
# * All other weights (attention, router, shared expert, biases) at `rest_bits`.
#
# 4-bit formats carry scales. Use 4.25 bits. This is INT4 with a 16-bit scale per 64 weights, or MXFP4
# with an 8-bit scale per 32.

# %% exercise
def weights_gb(model, rest_bits, expert_bits):
    ### BEGIN SOLUTION
    emb = model.embedding_params()
    exp = model.layers * model.n_experts * model.expert_matmul_params() if model.is_moe else 0
    rest = model.total_params() - emb - exp
    return (rest * rest_bits + exp * expert_bits + emb * 16) / 8 / 1e9
    ### END SOLUTION

# %% check
g = configs.get
assert round(weights_gb(g("gpt-oss-20b"), 16, 4.25), 1) == 13.8           # "within 16GB of memory"
assert round(weights_gb(g("gpt-oss-120b"), 16, 4.25), 1) == 65.2          # "fits a single 80GB GPU"
assert round(weights_gb(g("qwen3-30b-a3b"), 4.25, 4.25), 1) == 17.1       # a GPTQ-Int4 checkpoint, estimated
assert round(weights_gb(g("qwen1.5-moe-a2.7b"), 4.25, 4.25), 1) == 8.5
for key in MOES:
    for scheme, bits in configs.SCHEMES.items():
        assert np.isclose(weights_gb(g(key), *bits), configs.weight_bytes(g(key), scheme) / 1e9)
print(f"✅ gpt-oss-20b MXFP4 {weights_gb(g('gpt-oss-20b'), 16, 4.25):.1f} GB; OLMoE 16-bit "
      f"{weights_gb(g('olmoe-1b-7b'), 16, 16):.1f} GB vs 4-bit experts {weights_gb(g('olmoe-1b-7b'), 16, 4.25):.1f} GB")

# %% [markdown]
# ## Exercise 5.2 — KV room and sessions
#
# Write `kv_room(model, gpu, weights_gib, max_model_len, util=0.92, overhead_gib=1.5)`. It returns
# `(kv_gib, kv_tokens, sessions)`:
#
# * KV GiB = util × `gpu.memory_gib` − overhead − weights.
# * tokens = floor(KV bytes / `model.kv_bytes_per_token()`).
# * sessions = tokens / `max_model_len` (the "Maximum concurrency" of vLLM).
#
# Negative room means that vLLM does not start.

# %% exercise
def kv_room(model, gpu, weights_gib, max_model_len, util=0.92, overhead_gib=1.5):
    ### BEGIN SOLUTION
    kv = util * gpu.memory_gib - overhead_gib - weights_gib
    tokens = int(kv * configs.GiB // model.kv_bytes_per_token()) if kv > 0 else 0
    return kv, tokens, tokens / max_model_len
    ### END SOLUTION

# %% check
for key in MOES:
    for gname in ("T4", "L4"):
        m, gg = g(key), configs.gpu(gname)
        f = offload.fit(m, gg, "int4", max_model_len=4096)
        kv, tok, ses = kv_room(m, gg, f.weights_gib, 4096)
        assert np.isclose(kv, f.kv_gib) and tok == f.kv_tokens and np.isclose(ses, f.sessions)
kv, tok, ses = kv_room(g("olmoe-1b-7b"), configs.gpu("T4"), configs.weight_bytes(g("olmoe-1b-7b"), "fp16") / configs.GiB, 4096)
assert kv < 0 and tok == 0
kv3, tok3, ses3 = kv_room(g("qwen3-30b-a3b"), configs.gpu("L4"), configs.weight_bytes(g("qwen3-30b-a3b"), "int4") / configs.GiB, 8192)
print(f"✅ OLMoE 16-bit on a T4: {kv:.1f} GiB of KV (does not start); Qwen3-30B-A3B INT4 on an L4: "
      f"{kv3:.1f} GiB = {tok3:,} tokens = {ses3:.1f} sessions of 8K")

# %% [markdown]
# ## Exercise 5.3 — how much to offload
#
# The vLLM flag `--cpu-offload-gb N` moves $N$ GiB of weights per GPU to pinned CPU memory. With
# `--cpu-offload-params experts`, it moves only the parameters whose name has an `experts` segment. These are
# the routed experts. Write `min_offload(model, gpu, kv_tokens, util=0.92, overhead_gib=1.5)`. It returns
# the smallest $N$, in steps of 0.5 GiB, that leaves room for `kv_tokens` tokens of KV with 16-bit weights.

# %% exercise
def min_offload(model, gpu, kv_tokens, util=0.92, overhead_gib=1.5):
    ### BEGIN SOLUTION
    need = configs.weight_bytes(model, "fp16") / configs.GiB + kv_tokens * model.kv_bytes_per_token() / configs.GiB
    short = need - (util * gpu.memory_gib - overhead_gib)
    return max(0.0, np.ceil(short / 0.5) * 0.5)
    ### END SOLUTION

# %% check
olmoe, T4 = g("olmoe-1b-7b"), configs.gpu("T4")
assert min_offload(olmoe, T4, 16_384) == 3.0
for tokens in (4096, 16_384, 65_536):
    for key in ("olmoe-1b-7b", "qwen1.5-moe-a2.7b"):
        assert min_offload(g(key), T4, tokens) == offload.min_offload_gib(g(key), T4, "fp16", kv_tokens=tokens)
assert min_offload(g("granite-3b-a800m"), T4, 16_384) == 0.0
print(f"✅ OLMoE on a T4 with 16K tokens of KV: --cpu-offload-gb {min_offload(olmoe, T4, 16_384):g}; with 64K: "
      f"{min_offload(olmoe, T4, 65_536):g} (of {configs.expert_bytes(olmoe, 'fp16') / configs.GiB:.1f} GiB of experts)")

# %% [markdown]
# ## Worked example: read the start-up log
#
# vLLM prints what it actually did. `offload.parse_startup_log` gets the capacity lines and the fused-MoE
# config line. The capacity lines use the words of vLLM v0.30.0. `servelab.sizing` in layer 04 examined
# these words and found them correct.
#
# On a T4 or L4, there is no tuned kernel config for OLMoE. Thus, expect *"Using default MoE config.
# Performance might be sub-optimal!"*. The two logs here are illustrative. We made them from `offload.fit`,
# thus they agree with it. On a real GPU, `kv_error_gib` is your calibration.

# %%
FIX = Path(hooks.FIXTURES)
for fname, gname, off in (("vllm_startup_olmoe_t4_offload.log", "T4", 3.0), ("vllm_startup_olmoe_l4.log", "L4", 0.0)):
    text = (FIX / fname).read_text()
    log = offload.parse_startup_log(text)
    pred = offload.fit(olmoe, configs.gpu(gname), "fp16", offload_gib=off)
    cmp_ = offload.compare_with_log(pred, log)
    print(f"{fname} [ILLUSTRATIVE]\n   {text.splitlines()[1][2:]}")
    print(f"   loaded {log['model_loading_gib']:.2f} GiB (predicted {cmp_['pred_weights_gib']:.2f}); KV {log['available_kv_gib']:.2f} GiB "
          f"= {log['kv_cache_tokens']:,} tokens, {log['max_concurrency']:.2f}x of {log['max_model_len']:,}; "
          f"default MoE config: {log['moe_default_config']}")

# %% [markdown]
# ## Exercise 5.4 — the price of each way off the GPU
#
# Write `offload_ms(gib, pcie_gbs)`. It gives the cost of UVA offload per step. This cost occurs at
# each step because UVA offload reads every offloaded byte over PCIe in every forward pass
# (GiB = $2^{30}$ bytes, GB/s = $10^9$).
#
# Then write `cpu_experts_ms(model, batch, cpu_bw_gbs=40, cpu_tflops=0.3)`. It gives the cost per step of
# CPU experts in the style of llama.cpp, as `max(read, compute)`:
#
# * read = layers × `stream.experts_touched(E, k, batch)` × bytes of one 4-bit expert
#   (`configs.expert_bytes(model, "int4-experts") / (layers × E)`), divided by the DRAM bandwidth.
# * compute = 2 × layers × batch × $k$ × `expert_params()` FLOPs, divided by the FLOP/s of the CPU.
#
# The two CPU numbers describe *your* host. Here they are assumptions. Measure them with a STREAM-like copy
# and a matmul.

# %% exercise
def offload_ms(gib, pcie_gbs):
    ### BEGIN SOLUTION
    return gib * configs.GiB / (pcie_gbs * 1e9) * 1e3
    ### END SOLUTION


def cpu_experts_ms(model, batch, cpu_bw_gbs=40.0, cpu_tflops=0.3):
    ### BEGIN SOLUTION
    one = configs.expert_bytes(model, "int4-experts") / (model.layers * model.n_experts)
    read = model.layers * stream.experts_touched(model.n_experts, model.top_k, batch) * one / (cpu_bw_gbs * 1e9)
    compute = 2 * model.layers * batch * model.top_k * model.expert_params() / (cpu_tflops * 1e12)
    return max(read, compute) * 1e3
    ### END SOLUTION

# %% check
assert round(offload_ms(4, 25)) == 172                                    # ~170 ms per step for 4 GiB at 25 GB/s
for b in (1, 4, 16, 64):
    assert np.isclose(cpu_experts_ms(olmoe, b), offload.cpu_expert_step_s(olmoe, b) * 1e3)
uva = offload_ms(3.0, T4.pcie_gbs)
print(f"   OLMoE on a T4, per step [simulated]: UVA offload of 3 GiB costs {uva:.0f} ms at any batch;")
for b in (1, 4, 16, 64):
    print(f"      batch {b:3d}: CPU experts {cpu_experts_ms(olmoe, b):6.1f} ms per step = {cpu_experts_ms(olmoe, b) / b:5.1f} ms/token; "
          f"UVA {uva / b:5.1f} ms/token")
print("✅ UVA offload is a fixed toll per step (amortised by batch); CPU experts scale with the batch")

# %% [markdown]
# ## Exercise 5.5 — where the two cross
#
# Write `uva_wins_from(model, gpu, gib, max_batch=512)`. It returns the smallest batch at which the UVA toll
# per token is less than the cost per token of the CPU experts. If there is no such batch, it returns None.
#
# * The UVA toll per token is `offload_ms(gib, gpu.pcie_gbs) / batch`.
# * The cost per token of the CPU experts is `cpu_experts_ms(model, batch) / batch`.
#
# Both paths also pay for the step of the GPU itself. This cost is of the same order in both, thus the
# function leaves it out.

# %% exercise
def uva_wins_from(model, gpu, gib, max_batch=512):
    ### BEGIN SOLUTION
    toll = offload_ms(gib, gpu.pcie_gbs)
    for b in range(1, max_batch + 1):
        if toll / b < cpu_experts_ms(model, b) / b:
            return b
    return None
    ### END SOLUTION

# %% check
b_t4 = uva_wins_from(olmoe, T4, 3.0)
assert b_t4 is not None and b_t4 > 1
assert cpu_experts_ms(olmoe, b_t4) > offload_ms(3.0, T4.pcie_gbs) >= cpu_experts_ms(olmoe, b_t4 - 1)
b_l4 = uva_wins_from(olmoe, configs.gpu("L4"), 3.0)
assert b_l4 <= b_t4                                                       # faster PCIe, earlier crossover
print(f"✅ [simulated] one user: CPU experts; from batch {b_t4} on a T4 (Gen3) or {b_l4} on an L4 (Gen4), "
      f"UVA offload is cheaper per token. 4-bit experts on the GPU avoid both tolls where the kernels exist.")

# %% [markdown]
# ## On a real GPU (T1)
#
# The free Colab/Kaggle T4 has 16 GB and compute capability 7.5. It has no bf16, no FP8 and no
# MXFP4. Thus use `--dtype half`. The checkpoint ids and GGUF files are on the Hub (verify):
#
# ```bash
# pip install "vllm==0.30.0"
# # 16-bit OLMoE with its experts partly in CPU memory: 3 GiB is Exercise 5.3's answer for 4 x 4K tokens
# # (Colab has ~12 GB of RAM: keep N modest)
# vllm serve allenai/OLMoE-1B-7B-0924-Instruct --dtype half --max-model-len 4096 \
#     --cpu-offload-gb 3 --cpu-offload-params experts 2>&1 | tee vllm-offload.log
# # a 4-bit MoE that fits outright
# vllm serve Qwen/Qwen1.5-MoE-A2.7B-Chat-GPTQ-Int4 --dtype half --max-model-len 4096 2>&1 | tee vllm-int4.log
# # 24 GB (L4 / RTX 4090): Qwen3-30B-A3B in INT4, gpt-oss-20b in MXFP4
# vllm serve Qwen/Qwen3-30B-A3B-GPTQ-Int4 --max-model-len 8192
# vllm serve openai/gpt-oss-20b
# # llama.cpp: experts on the CPU, the rest on the GPU
# llama-server -m <olmoe-1b-7b Q4 GGUF> -ngl 99 --n-cpu-moe 16 --port 8080
# ```
#
# Then set `MOELAB_URL=http://127.0.0.1:8000`. Run the next cell. It parses the log that you saved, and it
# measures the step at batch 1 and 8. llama-server also serves `/v1/completions`. To measure llama-server the same
# way, set `MOELAB_URL` to its port. We do not know if llama-server obeys `ignore_eos` (verify).

# %%
url = env.server_url()
if url:
    for f in ("vllm-offload.log", "vllm-int4.log"):
        if Path(f).exists():
            print(f, offload.parse_startup_log(Path(f).read_text()))
    name = env.served_model(url, env.auth_headers())
    for b in (1, 8):
        pt = stream.measure_itl(url, name, b, output_tokens=64, headers=env.auth_headers())
        print(f"MEASURED {name} batch {b}: median ITL {pt.median_itl_ms:.1f} ms, {pt.tokens_per_s:.1f} tok/s")
elif env.may_start_vllm() and env.gpu_count() >= 1:
    flags = ["--max-model-len", "4096"] + (["--dtype", "half"] if not GPU.bf16 else [])
    off = min_offload(olmoe, GPU, 16_384)
    if off:
        flags += ["--cpu-offload-gb", f"{off:g}", "--cpu-offload-params", "experts"]
    with env.VLLMServer(olmoe.hf_id, flags, log_path="vllm-offload.log") as u:
        print(offload.parse_startup_log(Path("vllm-offload.log").read_text()))
        for b in (1, 8):
            pt = stream.measure_itl(u, olmoe.hf_id, b, output_tokens=64)
            print(f"MEASURED batch {b}: median ITL {pt.median_itl_ms:.1f} ms")
else:
    print("T0: no MOELAB_URL and no local GPU + vLLM (MOELAB_START_VLLM=1); every number above is simulated or illustrative.")

# %% [markdown]
# ## Worked example: a report for the review
#
# `moelab.report` writes what you found, with its provenance on each section. Thus, when you paste a table
# into a design document, the table shows if its data is measured, simulated or illustrative. The method `.save()`
# writes Markdown and JSON to `results/`. Here, the notebook only prints the report.

# %%
from moelab.report import Report

rep = Report(f"OLMoE-1B-7B on one {GPU.name}")
rep.add("What fits", env.SIMULATED, "\n".join(offload.fit(olmoe, GPU, s).line() for s in ("fp16", "int4")))
rep.add("Offload toll vs CPU experts, per step", env.SIMULATED,
        "\n".join(f"batch {b:3d}: UVA {offload_ms(3.0, GPU.pcie_gbs):6.1f} ms, CPU experts {cpu_experts_ms(olmoe, b):6.1f} ms"
                  for b in (1, 16, 64)), crossover_batch=uva_wins_from(olmoe, GPU, 3.0))
rep.add("Start-up log", env.MEASURED if url else env.ILLUSTRATIVE,
        (FIX / "vllm_startup_olmoe_t4_offload.log").read_text().splitlines()[5] if not url else "see vllm-offload.log")
print(rep.to_markdown())

# %% [markdown]
# ## In a design review
#
# **Two minutes:** "The memory bill of an MoE is its total parameter count. Thus a 7B-total MoE is a 14 GB
# problem on a 16 GB card, but it computes like a 1.3B model. There is no KV cache left. We have three ways
# out.
#
# "Four-bit experts decrease the expert bytes by about 3.8x and keep everything on the GPU. That is the
# default where the kernels exist. We use it after an accuracy check on our evals, and we keep the router in
# 16-bit.
#
# "The CPU offload of vLLM keeps some weights in pinned host memory. It reads them over PCIe at each step.
# This is a constant toll per step, and only a large batch amortises it.
#
# "The CPU experts of llama.cpp read only the touched experts and compute them on the CPU. That is the correct
# shape for a single user, but it does not scale with batch.
#
# "Also, whatever we select, the memory that stays is KV cache. MoE does not make it smaller."
#
# **Drill 1.** *We offloaded 3 GiB with `--cpu-offload-gb`. Routing is sparse, thus only the touched experts
# cross PCIe, correct?* No. UVA offload reads the offloaded tensors in every forward pass, and the routing
# does not change this. At ~12 GB/s (T4, PCIe Gen3, verify), 3 GiB is ~0.27 s per step.
#
# **Drill 2.** *Can we serve gpt-oss-20b on a free T4?* Not with vLLM. Its MXFP4 path needs compute
# capability 8.0 and bf16 activations. A T4 is 7.5 and has no bf16. An L4 (24 GB, 8.9) runs it.
#
# **Drill 3.** *Which layers do we keep in 16-bit when we quantize an MoE?* The router (gate) and the
# shared-expert gate. Routing is sensitive to quantization error (the MoE examples of llm-compressor keep
# `mlp.gate` in 16-bit). Also, these layers are small. The experts are where the bytes are.
