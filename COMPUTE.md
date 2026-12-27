# Compute — where to run each tier, what it costs, and how not to overspend

Where every notebook and deploy target in this repo can run, from a laptop to Google Cloud: the four run tiers,
free and cheap GPU options, what obtaining GPUs on GCP involves, which lab needs which tier, and the habits that
keep a paid session from becoming a bill. The study plan that uses these tiers is [`CURRICULUM.md`](CURRICULUM.md).

*Prices are approximate, as of 2026-12-27 (Google Cloud prices for us-central1). They move; everything marked
`(verify)` and everything in the Verify list (§9) should be re-checked before you rely on it. The previous check was
of 2026-09-26. Since then the figures that moved most are the Spot prices: this page gave \$0.06–0.28/hr for an L4 and
\$3.7 for an H100, against \$0.42 and \$6.59 now. Some cores and labs keep the September price as a tested input, and
say so.*

---

## The one-minute version

- **T0 is $0 and teaches every concept:** a laptop, Colab CPU or CI. A laptop with Docker adds the local Kubernetes
  (kind) and compose stacks for layers 03 and 05, the gateway's compose stack of layer 06, and the container
  sandboxes and the Postgres + pgvector memory store of layer 07. No GPU needed.
- **T1 (one GPU) is free** on Colab or Kaggle (T4), or about \$0.35–0.9/hr for a 24 GB GPU (RTX 4090 on RunPod or
  Vast.ai, L4 on GCP).
- **T2 (several GPUs) is free over PCIe** on Kaggle's 2×T4. NVLink needs a rented 2–8× A100/H100 box for about an
  hour: roughly \$2–10 for two GPUs, \$35–37 for eight H100s.
- **T3 (GCP managed) is optional.** GPUs need a paid billing account (Free Trial credits cannot run them) and quota.
  L4 is easy to obtain; A100 and H100 are not, and an on-demand H100 comes only as an 8-GPU VM at about \$88/hr. T4 is
  easy too, but leaves Google Cloud on 2027-08-01 `(verify)`.
- **Rent A100 and H100 elsewhere for a short session.** One H100 costs \$2.7–4.9/hr there against \$4.8–6.6 on Google
  Cloud, and an A100 costs least on a marketplace. DWS flex-start is close to Lambda and RunPod's Secure Cloud for an
  A100 or a full 8× H100 machine, if you hold the quota and can wait (§5.3). Otherwise use GCP for the managed-service
  view, on L4 Spot with scale-to-zero.
- **Every paid session:** run the T0 path first, set an auto-stop, tear down (`terraform destroy`, terminate the
  pod), then check that nothing is left running.

---

## 1. Run tiers

| Tier | Where | Cost | Used for | What it cannot show |
|---|---|---|---|---|
| **T0** | laptop / Colab CPU / CI | $0 | the core concept: simulators, calculators, from-scratch implementations. Every concept is learnable here. | real kernel timings, real bandwidths, real engine latencies — T0 output of those is labelled "simulated" |
| **T1** | one small GPU: Colab or Kaggle T4 (free), a rented 24 GB GPU (RTX 4090 or L4, ~\$0.35–0.9/hr), GCP L4 Spot | free–\$0.9/hr | real kernels, real vLLM with a 0.5–2B model, real metrics | anything that happens between GPUs |
| **T2** | a multi-GPU box, ideally with NVLink (Kaggle 2×T4 over PCIe is free; RunPod, Vast.ai or Lambda 2–8× A100/H100 for ~1 h) | \$0 on Kaggle; for an hour with NVLink ~\$2–10 (two GPUs), ~\$35–37 (8× H100 SXM) | collective bandwidth, P2P and NVLink, tensor parallelism | managed-cloud integration |
| **T3** | GCP managed services (GKE, Cloud Run, Inference Gateway, DWS) via Terraform | pay per use; defaults L4 + Spot + scale-to-zero | how it looks in production on one cloud | nothing conceptual that T0 lacks; it adds the product surface |

Notebooks at T1 and above detect the GPU, Docker, cluster or cloud they need. If it is missing they run a labelled
T0 path and print the commands to run on real hardware, so no notebook requires hardware you do not have.

### 1.1 Where to run what

| You want to | Cheapest faithful option |
|---|---|
| learn any concept in the repo | T0: a laptop or Colab CPU |
| time a kernel, measure memory bandwidth, load weights | Colab or Kaggle T4 |
| serve a real model with vLLM | Colab or Kaggle T4 with a 0.5–2B model and `--dtype half` (vLLM picks its Triton attention backend there); a 24 GB GPU for 7–8B models at 16-bit |
| try FP8 | a GPU with compute capability 8.9 or higher: RTX 4090 (RunPod, Vast.ai) or L4 (GCP Spot) |
| try FP4 (NVFP4 W4A4) | one rented Blackwell GPU: RTX PRO 6000 (GCP G4 at ~$1.8/hr on Spot, Cloud Run, RunPod) or B200 `(verify)` |
| serve a thinking model | Colab or Kaggle T4 with `Qwen/Qwen3-0.6B`, `--reasoning-parser qwen3` and `--dtype half`; a 24 GB GPU for a 4B model |
| distil a small student from a served teacher | Colab or Kaggle T4: `Qwen/Qwen2.5-1.5B-Instruct` in vLLM with `--dtype half` writes the data, then TRL trains `Qwen/Qwen2.5-0.5B-Instruct` on the same card; a 24 GB GPU for a Qwen3-4B target with a Qwen3-0.6B draft |
| measure NCCL collectives over PCIe | Kaggle 2×T4 |
| compare tensor and expert parallelism for an MoE | Kaggle 2×T4 with a small MoE in vLLM |
| measure NVLink P2P and busbw | 2× A100 or H100 SXM on RunPod, Vast.ai or Lambda for an hour |
| practise Kubernetes GPU scheduling, Kueue, gangs | kind with fake GPU capacity on a laptop — no GPU needed |
| run llm-d and an inference router locally | Docker compose or kind with `llm-d-inference-sim` — no GPU needed |
| put one gateway in front of several model providers | the gateway and fake providers over localhost HTTP at T0, or the three-container compose stack on a laptop with Docker — no GPU needed; one vLLM on a Colab or Kaggle T4 as a real upstream |
| run model-generated code behind a real kernel boundary | Docker with gVisor (`runsc`) on Linux, or a GKE Sandbox node pool; kind cannot run gVisor — no GPU needed |
| keep an agent's long-term memory in a real database | SQLite with FTS5 at T0 (in the standard library); Postgres + pgvector in Docker compose on a laptop — no GPU needed |
| see the managed-cloud version | GCP: L4 Spot node pools that scale from zero, Cloud Run GPU that scales to zero |

---

## 2. Choosing a GPU for an experiment

What the GPUs you are likely to rent can and cannot show. All values `(verify)`; the dated catalogue the notebooks
compute with is `roofline.specs` in [`roofline-core`](01-hardware-gpu-fabric/roofline-and-fabric/roofline-core/).

```mermaid
flowchart LR
    accTitle: A decision flow that picks a GPU by asking in turn whether the experiment needs FP4, NVLink or MIG, or FP8, and ends on a free T4 when it needs none of them.
    E([experiment]) --> F4{FP4?}
    F4 -- yes --> BW["B200 or<br/>RTX PRO 6000"]
    F4 -- no --> NV{NVLink<br/>or MIG?}
    NV -- yes --> AH["A100 or H100<br/>SXM for NVLink"]
    NV -- no --> F8{FP8?}
    F8 -- yes --> CC["L4 or<br/>RTX 4090"]
    F8 -- no --> T4["T4 with<br/>--dtype half"]
```

*Read it left to right: each diamond asks whether the experiment needs a feature that, by the bullets below, only
some GPUs have, and the first yes names the cheapest GPUs that have it. The last no ends on a free T4, which has no BF16
and no TF32, so vLLM runs with `--dtype half` there; a 7–8B model at 16-bit needs a 24 GB GPU instead (§1.1); a
decode-bound measurement wants bandwidth, where an RTX 4090 has about 3× an L4's. One that needs two
features, such as FP8 and NVLink, needs a GPU with both in the table, here an H100 SXM; the table also marks MIG on
the RTX PRO 6000 `(verify)`, which has no NVLink.*

| GPU | Memory | Bandwidth | Compute capability | BF16 | FP8 | NVLink | MIG | Cheapest places |
|---|---|---|---|---|---|---|---|---|
| T4 | 16 GB GDDR6 | ~320 GB/s | 7.5 | no (use FP16) | no | no | no | Colab free, Kaggle (2×), GCP N1 (until 2027-08-01 `(verify)`) |
| L4 | 24 GB GDDR6 | ~300 GB/s | 8.9 | yes | yes | no | no | GCP G2 (Spot), Cloud Run |
| RTX 4090 | 24 GB GDDR6X | ~1.0 TB/s | 8.9 | yes | yes | no | no | Vast.ai, RunPod |
| A100 40/80 GB | HBM2 / HBM2e | ~1.6–2.0 TB/s | 8.0 | yes | no | SXM: ~600 GB/s | yes | Vast.ai, RunPod, Lambda, GCP A2 |
| H100 80 GB | HBM3 (SXM) / HBM2e (PCIe) | ~3.35 TB/s SXM, ~2.0 TB/s PCIe | 9.0 | yes | yes | SXM: ~900 GB/s | yes | Vast.ai, RunPod, Lambda, GCP A3 |
| RTX PRO 6000 Blackwell | 96 GB GDDR7 | ~1.6 TB/s | 12.0 | yes | yes (and FP4) | no | yes `(verify)` | GCP G4, Cloud Run, RunPod |

Consequences for the labs:

- **Decode-bound experiments care about bandwidth per dollar.** An RTX 4090 has about 3× an L4's memory bandwidth. At
  a Vast.ai price of ~\$0.45/hr against \$0.42 for an L4 on Spot, that is about 3× the bandwidth per dollar; at RunPod's
  \$0.89 (Secure Cloud) it is about 1.6×. ITL and bandwidth measurements look very different on the two.
- **A T4 has no BF16 and no TF32.** Run vLLM with `--dtype half`, and read only the fp32 and fp16 rows of a GEMM
  sweep. vLLM v0.30.0, the version layer 04 pins, supports compute capability 7.5 and up, so a T4 works and a V100
  or a P100 does not; FlashAttention is not available on a T4, so vLLM falls back to its Triton attention backend
  (`TRITON_ATTN`) `(verify)`. The details are in layer 04's
  [`deploy/any-gpu`](04-inference-engine/serving-engine/vllm-serving-lab/deploy/any-gpu/README.md).
- **FP8 needs compute capability 8.9 or higher** (L4, RTX 4090, H100). On a T4 (or an A100) an FP8 checkpoint loads
  but runs weight-only, and a T4 has no FP8 KV-cache backend; the T4's quantized paths are INT4 weight-only and INT8
  W8A8. `python3 -m quantlab plan --gpu T4` in layer 04's
  [`quant-lab`](04-inference-engine/quantization/quant-lab/) prints the table for the pinned vLLM `(verify)`.
- **FP4 (NVFP4 W4A4) needs Blackwell** (B200 or RTX PRO 6000) and CUDA 12.8 or later; only the quantization lab's
  notebook 05 asks for one, and it has a T0 path `(verify)`.
- **NVLink needs SXM A100/H100** (or PCIe cards joined by a bridge). Kaggle's 2×T4, GCP's 2×L4 `g2-standard-24` and
  multi-4090 boxes are PCIe-only: useful as the contrast, not as the thing being measured.
- **MIG needs an A100/H100-class GPU;** time-slicing works on any GPU.

---

## 3. Free options

### 3.1 Laptop or CI (T0)

- Python 3.10+ with numpy runs every core; the labs' `requirements.txt` add what their notebooks need. One
  exception: the optional Mistral Workflows path of the durable lab (`lra-gcp`'s `mistral` extra) needs Python 3.12
  or later for `mistralai-workflows` (4.4.0, 2026-12-22, declares `>=3.12,<3.16`; the lab was tested on 3.15.0
  `(verify)`); the rest of the lab, the Mistral adapter included, runs on 3.11.
- Docker is needed only for the local cluster and serving stacks: layer 03's
  [`deploy/kind/`](03-kubernetes-gpu/gpu-scheduling/k8s-gpu-lab/deploy/kind/) (kind with fake `nvidia.com/gpu`
  capacity, Kueue, JobSet, LWS; optional KWOK for hundreds of fake nodes) and layer 05's
  [`deploy/local/`](05-orchestrator/serving-orchestration/inference-gateway-lab/deploy/local/) (compose) and
  [`deploy/kind/`](05-orchestrator/serving-orchestration/inference-gateway-lab/deploy/kind/) (llm-d Router with
  `llm-d-inference-sim`). Without Docker those notebooks fall back to bundled simulators. On Apple silicon, check
  that the images publish an arm64 variant `(verify)`.
- GCP Free Trial credits cannot pay for GPUs, but they can pay for CPU-only practice: a small VM to host kind,
  `terraform plan`, a GKE cluster without its GPU pool `(verify)`.

### 3.2 Google Colab (T1)

- Free tier: a T4 16 GB when available, with no published weekly quota and no guarantee; sessions up to ~12 h and
  shorter when idle `(verify)`. Paid tiers can offer L4 or A100 through compute units `(verify)`.
- Choose *Runtime → Change runtime type → T4 GPU*. Every notebook's first cell clones this repo and installs its lab
  ([`COLAB.md`](COLAB.md)).
- Good for: layer 01 lab notebooks 01, 02 and 04; layer 02 lab notebooks 02 and 05; layer 04 lab notebooks 02–05
  (except FP8).
- PyTorch with CUDA is preinstalled (on Kaggle too), so the labs' GPU paths need no extra install; `pip install vllm`
  brings the PyTorch version vLLM pins and takes several minutes `(verify)`.
- Not for: more than one GPU, Docker, kind or compose.

### 3.3 Kaggle (T1, and T2 without NVLink)

- Free: 2×T4, about 30 GPU-hours a week `(verify)`, PCIe only. Pick *GPU T4 x2*; Kaggle retired its other free GPU,
  the P100, on 2026-09-15 `(verify)`. It is the only free two-GPU box: real NCCL
  collectives, `nvidia-smi topo -m`, P2P over PCIe (check whether peer access is enabled; NCCL falls back to host
  memory if not `(verify)`), and nccl-tests via the recipe in layer 02's
  [`deploy/any-gpu/`](02-cuda-nccl-runtime/cuda-and-nccl/cuda-nccl-lab/deploy/any-gpu/).
- Switch *Internet* on in the notebook settings to clone and pip-install; it requires a phone-verified account
  `(verify)`.
- The Colab bootstrap cell does nothing on Kaggle. Upload or import the lab notebook, add this as its first cell,
  then run the rest; the bootstrap finds the package by walking up from the working directory:

```
!git clone --depth 1 https://github.com/aniryou/full-stack-agentic-engineer /kaggle/working/fsae
%cd /kaggle/working/fsae/02-cuda-nccl-runtime/cuda-and-nccl/cuda-nccl-lab
!pip install -q -e .
```

---

## 4. Cheap GPU providers

| Provider | What you get | Billing | Multi-GPU and NVLink | Approx. price (Dec 2026, verify) | Stopping vs deleting |
|---|---|---|---|---|---|
| **RunPod** | a container ("pod") from an image you choose; no driver or kernel-module control, no Kubernetes | per second | multi-GPU pods; NVLink on SXM types | RTX 4090 ~\$0.34/hr (Community Cloud), \$0.89 (Secure Cloud); A100 80 GB SXM \$1.39 / \$2.19; H100 PCIe \$2.89 (Secure), SXM \$2.69 / \$4.39 | a stopped pod still bills its volume disk; terminate it to end all charges `(verify)` |
| **Vast.ai** | a container on a marketplace host; same limits; reliability varies by host | per second `(verify)` | depends on the host: filter on GPU count and SXM/NVLink | medians: RTX 4090 ~\$0.45/hr; A100 80 GB ~\$0.74–1.14/hr; H100 ~\$3.3–3.5/hr, from \$1.73 | a stopped instance still bills storage; destroy it `(verify)` |
| **Lambda** | a full VM with root; driver and CUDA preinstalled `(verify)` | per minute `(verify)` | 1–8 GPU instances; 8× SXM with NVLink `(verify)` | A100 40 GB \$1.99/hr; H100 PCIe \$3.79, SXM \$4.89; 2× H100 SXM \$9.58; 8× H100 SXM \$36.72 | instances are terminated, not stopped `(verify)` |
| **Modal** | serverless containers defined in Python; scale to zero | per second `(verify)` | several GPUs per container `(verify)` | $30 of free credit a month `(verify)` | nothing runs between calls unless you keep containers warm |

The Lambda prices come from a price catalogue of 2026-12-01. RunPod's Secure Cloud prices are from search extracts of
its own pages (the H100 SXM page is dated 2026-12-09), its Community prices and the Vast.ai and Modal ones partly from
aggregators, so read the provider's page before you rent. An H100 PCIe on Lambda was about \$3.3/hr in September.

**Container or VM.** In a container (RunPod, Vast.ai, Modal) the host already runs the NVIDIA driver and injects
`/dev/nvidia*` and the driver libraries; your image brings the CUDA userland. That is exactly the view layer 02's
`05_how_a_container_sees_a_gpu` explains, and it is all that layers 01 and 04 and layer 02's kernels and NCCL
collectives need. You cannot change the driver, enable MIG, load kernel modules or, usually, run Docker or
Kubernetes inside `(verify)`, so start the pod from the image a `deploy/any-gpu/` recipe names (for example
`vllm/vllm-openai`) instead of calling `docker run`. On a VM (Lambda, GCP) you own the host — the driver, the NVIDIA
Container Toolkit, `docker run --gpus all`, a single-node Kubernetes if you want a real device plugin — at the price
of doing that setup yourself.

**Which to pick.** RunPod or Vast.ai for T1 on a 4090 and for short T2 NVLink sessions; Lambda when you need a VM
(Docker with `--gpus all`, building nccl-tests, 8× H100 SXM); Modal for scripted, repeatable benchmark runs that
scale to zero.

---

## 5. Google Cloud

This section covers capacity and cost. The map of the stack to Google Cloud products is
[`GOOGLE-CLOUD.md`](GOOGLE-CLOUD.md).

### 5.1 Before the first GPU

1. **Billing.** GPUs cannot be used on a Free Trial billing account. Upgrade it to a paid account; remaining trial
   credits are kept. For accounts created from 2026-11-16, the credit reportedly no longer pays for Gemini models
   `(verify)`.
2. **Quota.** GPUs have a global `GPUS_ALL_REGIONS` quota and a per-region quota per GPU model, and both often
   start at zero. Request one or two of what the lab needs (*IAM & Admin → Quotas & System Limits* `(verify)`).
   Spot capacity draws on the preemptible quota if you have requested one, otherwise on the standard quota
   `(verify)`, and Cloud Run GPUs have their own quota `(verify)`.
3. **Approval.** T4 and L4 requests are usually approved quickly. A100 and H100 are hard to obtain for new or
   individual accounts: plan GCP work around L4 and rent A100/H100 elsewhere (§4) unless you already hold the quota
   (§5.3 compares the prices). `gcloud compute advice capacity` estimates how obtainable Spot or flex-start VMs of a
   shape are before you create one; it gives no advice for on-demand capacity and reserves nothing. The command is in
   gcloud's GA track from 2026-10-13, but Google's guide still marks the feature as a Preview `(verify)`.
4. **One project per lab,** with a budget and alerts (§8), so a whole lab can be torn down or shut down at once.

### 5.2 GPUs on GCP: shapes, prices, obtainability

Prices are per hour for the whole machine in us-central1, read on 2026-12-27 `(verify)`.

| GPU | Machine types | On-demand | Spot | DWS flex-start (§5.3) | Obtainability for an individual account |
|---|---|---|---|---|---|
| T4 16 GB | N1 with T4s attached; end of support on 2027-08-01 `(verify)`, so use G2 for new work | \$0.35 for the GPU alone, ~\$0.54 with an `n1-standard-4` | \$0.21 for the GPU alone, ~\$0.31 with the VM | — | quota usually approved quickly |
| L4 24 GB | G2: `g2-standard-4` (1 GPU) … `g2-standard-24` (2 GPUs) | \$0.71 (1 GPU), \$2.00 (2 GPUs) | \$0.42 (1 GPU), \$1.20 (2 GPUs) | no discount: the on-demand price | easy; also on Cloud Run and GKE |
| RTX PRO 6000 96 GB | G4: `g4-standard-48` (1 GPU); the price list also has 1/8, 1/4 and 1/2 of a GPU (`g4-standard-6`, `-12`, `-24`), GA from 2026-04-22 | \$4.50 (1 GPU) | \$1.78 (1 GPU); \$0.51 for the 1/4 part, ~24 GB | \$2.25 (1 GPU) | generally available; also on Cloud Run |
| A100 40 GB | A2: `a2-highgpu-1g`; `a2-highgpu-2g` and up for NVLink between GPUs | \$3.67 (1 GPU), \$7.35 (2 GPUs) | \$2.20 (1 GPU), \$4.41 (2 GPUs) | \$2.00 (1 GPU), \$4.00 (2 GPUs) | hard |
| A100 80 GB | `a2-ultragpu-1g` and up | \$5.07 (1 GPU) | \$3.04 (1 GPU) | \$2.40 (1 GPU) | hard |
| H100 80 GB | A3: on demand only as `a3-highgpu-8g`; the 1-, 2- and 4-GPU shapes have Spot and flex-start prices only | \$88.49 for 8 GPUs (\$11.06 per GPU) | \$52.70 for 8 GPUs; \$6.59 per GPU, also as one `a3-highgpu-1g` | \$38.32 for 8 GPUs (\$4.79 per GPU) | hard; one on-demand NVLink hour costs ~\$88 |
| H100 Mega, H200, B200 | A3 Mega (GPUDirect-TCPXO); A3 Ultra and A4 (GPUDirect RDMA over ConnectX-7 NICs) | \$93.40; \$84.81 (a list price: Google's machine page says that A3 Ultra and A4 cannot be created on demand); A4 not listed | \$52.60; \$50.87; \$43.60 | \$40.32; \$42.40; \$64.44 | not a learning-budget option: 8 GPUs at a time |
| GB200, GB300 and Vera Rubin NVL72 | A4X (ConnectX-7), A4X Max (ConnectX-8), A5X (ConnectX-9, GA 2026-11-06 `(verify)`) | no price found | — | — | reserved capacity through the account team `(verify)` |

**The Spot price is regional.** Google's pages advertise up to 91 % off, but in us-central1 most of these shapes are
about 40 % below on demand (G4 about 60 %), and the price can change once a day. A price catalogue of 2026-12-24 has an
H100 on Spot at about \$1.3/hr in `europe-north1` and `australia-southeast2`, and an L4 between \$0.32 and \$0.68
depending on the region `(verify)`. Compare regions on the [Spot price page](https://cloud.google.com/spot-vms/pricing)
before you choose a zone.

### 5.3 Ways to get capacity

| Capacity type | What you get | Price | Catch | Where the labs use it |
|---|---|---|---|---|
| On-demand (`STANDARD`) | a VM or node now, if the zone has capacity and you have quota | list price | A100/H100 stock-outs; H100 only as an 8-GPU VM | fallback when Spot is unavailable |
| Spot (`SPOT`) | the same machine on spare capacity | ~40 % below on demand for G2, A2 and A3 in us-central1, ~60 % for G4; the lowest of Google's prices for G2, G4 and A4, but not for an A100 or H100 | can be preempted at any time with ~30 s notice `(verify)`; no capacity guarantee; the price moves by region and day | the default for every GPU VM and node pool in the labs' Terraform |
| DWS flex-start (`FLEX_START`) | ask for N GPUs; they are provisioned when capacity frees up and then run for a bounded time (10 minutes to 7 days `(verify)`), without preemption during the run `(verify)`; on GKE with queued provisioning the request is all-or-nothing, through a Kueue ProvisioningRequest | below Spot for A100 and H100 (\$4.79 against \$6.59 per H100-hour), above it for G4 and A4, no discount on L4 | an unknown wait; a bounded run; not offered for A4X, A4X Max or A5X `(verify)` | layer 03's optional flex-start pool (on L4, so it shows the queueing and saves nothing); the practical way to try A100/H100 without a reservation |
| DWS calendar mode | a block of capacity booked for fixed future dates: 1–90 days, requested at least 87 hours ahead (GA from 2025-12-17) | \$41.60/hr for `a3-highgpu-8g` (\$5.20 per GPU), \$90.22 for `a4-highgpu-8g` | only some machine series (A4, A3 Ultra, A3 Mega, A3 Edge, A3 High with 8 GPUs, H4D) and TPUs, and you pay for the whole window | not needed for the labs |
| Reservations and committed use | capacity held in a zone; 1- or 3-year commitments for discounts | billed whether used or not | idle cost | production only; a ComputeClass fallback list usually starts from one ([`CURRICULUM.md`](CURRICULUM.md) module 03.5) |

**Two price lists.** Google publishes flex-start and calendar prices twice, and both price the same thing: the whole
machine, with its vCPUs, memory and local SSD. The [accelerator price
page](https://cloud.google.com/products/compute/pricing/accelerator-optimized) gives them per region; the prices above
are its us-central1 values, and it lists no flex-start price for the 1-, 2- and 4-GPU A3 shapes. The [DWS price
page](https://cloud.google.com/products/dws/pricing) names no region and is about 20 % higher (10 % for G4): \$45.83
for `a3-highgpu-8g`, \$5.73 for one H100 as `a3-highgpu-1g`, \$2.40 for `a2-highgpu-1g`. H100 flex-start is below the
us-central1 Spot price on both pages; the A100 40 GB is not. Compare regions with the first page, and read your bill
to see which applies `(verify)`.

**Google Cloud or another provider?** The same jobs, per hour, with the prices of §4 and §5.2. Google Cloud's prices are
for us-central1 and cover the whole machine; the others are the hourly prices that the provider lists for the GPU:

| Job | Google Cloud: on demand / Spot / flex-start | Elsewhere, on demand | What follows |
|---|---|---|---|
| one A100 40 GB | \$3.67 / \$2.20 / \$2.00 | \$1.99 (Lambda) | flex-start costs the same; elsewhere there is no quota request and no queue |
| one A100 80 GB | \$5.07 / \$3.04 / \$2.40 | \$2.19 (RunPod Secure); \$1.39 (RunPod Community); ~\$0.74–1.14 (Vast.ai medians) | elsewhere: flex-start is 10 % above RunPod Secure and about twice a marketplace host |
| two A100s with NVLink | 40 GB: \$7.35 / \$4.41 / \$4.00 | 80 GB: \$4.38 (RunPod Secure), \$2.78 (Community) | Spot or flex-start costs about the same as RunPod Secure, for half the memory |
| one H100 | not sold singly / \$6.59 / \$4.79 (an eighth of the 8-GPU price) to \$5.73 (DWS page) | SXM: \$4.39 (RunPod Secure), \$4.89 (Lambda), \$2.69 (Community); PCIe, with about 60 % of the bandwidth: \$2.89 (RunPod), \$3.79 (Lambda) | elsewhere: flex-start is 9–31 % above RunPod Secure and between 2 % below and 17 % above Lambda; Spot is 35–50 % above both |
| eight H100s with NVLink | \$88.49 / \$52.70 / \$38.32 | \$35.12 (RunPod Secure, 8 × \$4.39); \$36.72 (Lambda) | flex-start is 4–9 % above (25–31 % at the DWS page's price); on demand costs about 2.4–2.5× |

So "rent A100 and H100 elsewhere" still holds for one GPU and for any on-demand run. For a full 8-GPU machine, or an
A100 compared with Lambda or RunPod's Secure Cloud, the price no longer decides if flex-start suits the job. What
decides is the quota, which is hard to get for an individual account, a queue of unknown length and a run that ends
after 7 days at the latest `(verify)`. Spot is above every rental in this table and can end the run at any moment. A
region with a low Spot price (§5.2) can reverse the H100 row.

### 5.4 What the labs create, and what bills besides the GPU

```mermaid
sequenceDiagram
    accTitle: In a GKE lab, the management fee and the CPU system pool bill from terraform apply to terraform destroy, the GPU node only while the Deployment has replicas and until the autoscaler removes it, and a PVC's disk can outlive the cluster.
    participant You
    participant C as GKE cluster
    participant G as GPU node
    participant D as PVC disk
    You->>C: terraform apply
    activate C
    Note over C: fee and system<br/>pool bill
    You->>C: Deployment with one replica
    C->>D: adds a disk
    activate D
    C->>G: adds a GPU node
    activate G
    You->>C: kubectl scale --replicas=0
    Note over G: empty for about<br/>ten minutes
    C->>G: autoscaler removes the empty node
    deactivate G
    You->>C: terraform destroy
    deactivate C
    Note over D: can outlive<br/>its cluster
    You->>D: sweep lists it, you delete it
    deactivate D
```

*One session of a lab on GKE (the 02, 03 and 05 rows below, with the vLLM Deployment of the 04 GKE row), read top to
bottom; the bar on a lifeline is the time that part bills. The GPU node bills only while the Deployment has replicas,
plus the wait before the autoscaler removes the empty node (about ten minutes by default `(verify)`); the management
fee and the CPU system pool bill from `terraform apply` until `terraform destroy` (the free tier offsets one zonal
cluster's fee `(verify)`). A PVC's disk can outlive its cluster (the sweep in §8 lists unattached disks), and the 02
and 03 rows add metric ingestion, the 05 row the load balancer.*

| Lab deploy target | Creates (defaults) | Keeps billing while idle |
|---|---|---|
| 01 [`gpu-bench-lab/deploy/gcp/terraform`](01-hardware-gpu-fabric/roofline-and-fabric/gpu-bench-lab/deploy/gcp/terraform/) | one Spot `g2-standard-4` (L4) VM from a Deep Learning VM image; a startup script runs the suite and uploads JSON to a GCS bucket; `max_run_duration` ends it; a variable switches to `a2-highgpu-2g` for NVLink | the boot disk until deleted; the bucket |
| 02 [`cuda-nccl-lab/deploy/gcp/terraform`](02-cuda-nccl-runtime/cuda-and-nccl/cuda-nccl-lab/deploy/gcp/terraform/) | zonal GKE Standard: a CPU system pool, an L4 Spot pool scaling 0→N, an optional time-sharing pool, an optional A100 MIG pool (off by default), DCGM and Managed Prometheus | the cluster fee, the system pool, metric ingestion |
| 03 [`k8s-gpu-lab/deploy/gcp/terraform`](03-kubernetes-gpu/gpu-scheduling/k8s-gpu-lab/deploy/gcp/terraform/) | zonal GKE Standard: a system pool, an L4 Spot pool 0→N, an optional flex-start queued-provisioning pool, GCS FUSE CSI, image streaming, Managed Prometheus | the cluster fee, the system pool, metric ingestion |
| 04 [`vllm-serving-lab/deploy/gcp/cloud-run`](04-inference-engine/serving-engine/vllm-serving-lab/deploy/gcp/cloud-run/) | a Cloud Run service with one L4, scaling to zero; weights from GCS or a Hugging Face token in Secret Manager | ~$1.42/h while an instance exists (8 vCPU, 32 GiB), idle or not; an idle GPU instance is scaled in after at most 10 minutes `(verify)`; the weights bucket |
| 04 [`vllm-serving-lab/deploy/gcp/gke`](04-inference-engine/serving-engine/vllm-serving-lab/deploy/gcp/gke/) | a vLLM Deployment on an L4 node pool, scraped by PodMonitoring | the GPU node for as long as the Deployment has replicas |
| 05 [`inference-gateway-lab/deploy/gcp/terraform`](05-orchestrator/serving-orchestration/inference-gateway-lab/deploy/gcp/terraform/) | zonal GKE Standard with the Gateway API, a proxy-only subnet, an L4 Spot pool 0→N, Managed Prometheus; the Gateway creates a regional external managed load balancer | the load balancer (~\$0.025/h, `(verify)`), the cluster fee, the system pool: ~\$0.16/h in all, with the free tier covering the fee |
| 06 [`gateway-lab/deploy/gcp`](06-gateway/llm-gateway/gateway-lab/deploy/gcp/) (a README with the commands' shape, not a tested script; no Terraform) | the gateway as a CPU Cloud Run service scaled from zero, built from the lab's image in Artifact Registry, with two Secret Manager secrets `(verify)`; its upstreams are the 04 lab's Cloud Run or GKE vLLM or the 05 lab's GKE Inference Gateway, which those labs create | nothing for the gateway itself at zero instances `(verify)`; its two secrets and the image storage (cents a month); the upstreams' own idle costs (the 04 and 05 rows above) |
| 07 [`sandbox-lab/deploy/gcp/terraform`](07-application-agent-framework/sandboxed-execution/sandbox-lab/deploy/gcp/terraform/) | zonal GKE Standard with private nodes and Dataplane V2, a one-node `e2-standard-2` system pool, a GKE Sandbox (gVisor) Spot pool 0→3, an Artifact Registry repository, Managed Prometheus; Cloud NAT only with `enable_nat = true`; no GPU | the cluster fee, the system pool ($0.067/h on demand in us-central1 `(verify)`), image storage, Cloud NAT if enabled |
| 07 [`memory-lab/deploy/gcp`](07-application-agent-framework/agent-memory/memory-lab/deploy/gcp/) (printed `gcloud` commands, no Terraform) | an Artifact Registry repository and the lab's image, two service accounts, a Secret Manager secret, a Cloud Run job on a weekly Cloud Scheduler trigger; the store is a Cloud SQL for PostgreSQL instance with pgvector that you create `(verify)`; the model is the serving lab's Cloud Run service | the Cloud SQL instance, per hour even when idle (the largest line) and its backups; image storage |

The 00 MoE, thinking and distillation labs and the 04 quantization lab add no Terraform: MoE's expert-parallel
Deployment runs on layer 02's cluster (its 2 × L4 `l4x2` pool), and the thinking, teacher and quantized models run on
the serving lab's Cloud Run and GKE targets above with different model ids and engine flags.

Notes that apply across labs:

- **GKE.** A cluster pays a management fee of \$0.10 per hour; the GKE free tier's \$74.40 monthly credit offsets one
  zonal (or Autopilot) cluster per billing account `(verify)`. With the GPU pool at zero, the CPU system pool is the
  idle cost. GKE installs the NVIDIA driver on GPU nodes itself (control plane 1.32.2-gke.1297000 or later), so there
  is nothing to install. The cluster autoscaler removes an empty GPU node only after it has been unneeded for a while
  (about ten minutes by default `(verify)`).
- **A cluster at zero nodes.** `--enable-cluster-scale-to-zero` (gcloud, 2026-11-17) takes a whole Standard cluster to
  zero nodes, system pool included, after three idle hours by default, from GKE 1.37.1-gke.3020000. The labs'
  Terraform does not use it, so their system node keeps billing.
- **CPU nodes.** An `e2-standard-2` costs \$0.067/h on demand and \$0.040 on Spot in us-central1. GKE Autopilot bills
  pods instead of nodes: \$0.0445 per vCPU-hour and \$0.0049 per GiB-hour on demand (2026-12-27, `(verify)`). These are
  the inputs for the cost of a sandbox execution in layer 07.
- **Cloud Run GPU.** L4 (24 GB; at least 4 vCPU and 16 GiB) and RTX PRO 6000 (96 GB; at least 20 vCPU and 80 GiB),
  billed per second, scale to zero. Without zonal redundancy the GPU is \$0.67/h (L4) or \$1.31/h (RTX PRO 6000); with
  it, \$1.05 or \$2.05. vCPU and memory are extra (\$0.000018 per vCPU-second, \$0.000002 per GiB-second), so the
  smallest L4 instance costs about \$1.05/h and the smallest RTX PRO 6000 instance about \$3.19/h `(verify)`.
- **Cloud Run or a VM.** GPU services use instance-based billing, so an idle instance costs money until it is scaled
  in. Against a `g2-standard-4` that stays up all the time (\$0.71/h on demand), the smallest L4 instance is cheaper
  only if it exists for less than about 68 % of the time (0.707 ÷ 1.046); against Spot (\$0.42/h), less than about
  40 %. The 04 lab's larger instance (\$1.42/h) lowers the two figures to about 50 % and 30 %. A VM that you delete after
  the run costs less per hour than either, so Cloud Run pays off for sporadic requests. Two Previews widen the
  range: half of an RTX PRO 6000 (48 GB of GPU memory, 10 to 16 vCPU and at least 40 GiB; release notes of 2026-11-18
  and the GPU page) and GPU jobs of up to 12 hours (release notes of 2026-10-30).
- **Everything else:** boot and persistent disks (a PVC's disk can outlive its cluster), GCS buckets for weights and
  results, Artifact Registry images, static IPs, Cloud NAT if you use private nodes. Downloading a model is ingress
  and free; results leaving the region are egress.

### 5.5 TPUs

No module needs a TPU. TPU v5e, v6e (Trillium) and v7 (Ironwood: 192 GiB of HBM and ~4.6 PFLOPS FP8 per chip) are
available through GKE and as Compute Engine VMs `(verify)`. Ironwood has been generally available since 2026-03-31
(TPU release notes; Google announced it on 2026-04-22). In us-central1 an Ironwood chip costs \$12.00 per
hour on demand, \$6.00 with flex-start and \$4.53 on Spot (2026-12-27, `(verify)`).

The eighth generation, TPU 8t for training and TPU 8i for serving, was announced on 2026-04-22 and is still "coming
soon" on 2026-12-27: do not plan on it.

vLLM runs on TPU through plugins: `vllm-torchtpu` for PyTorch models (first release 2026-10-19; tested on Ironwood), and
the older JAX plugin `vllm-tpu`, now called vLLM JAX `(verify)`. A TPU module is in the backlog
([`CURRICULUM.md`](CURRICULUM.md) §6).

---

## 6. Which lab needs which tier

Every core runs entirely at T0, and every lab notebook has a T0 path (the second column). "Real run" is the tier at
which a lab notebook's numbers become measurements.

### 00 · [`moe-lab`](00-foundations/mixture-of-experts/moe-lab/)

| Notebook or target | T0 path | Real run | Cheapest real option | GCP (T3) |
|---|---|---|---|---|
| `01_a_tiny_moe_in_torch` | torch on a CPU trains the tiny MoE (a real run, seconds); without torch, curves this code recorded | — | — | — |
| `02_watch_the_router` | bundled router traces in vLLM's format (illustrative), or the tiny MoE's own traces with torch | T1: forward hooks on OLMoE-1B-7B through transformers, or `vllm serve --enable-return-routed-experts` | Colab or Kaggle T4 (OLMoE-1B-7B in fp16) | — |
| `03_batch_vs_weight_stream` | the roofline with stated efficiencies (simulated) | T1: decode step time against batch for an MoE and a dense model in vLLM | Colab or Kaggle T4; a 24 GB L4 or RTX 4090 | a single-GPU MoE is layer 04's Cloud Run or GKE deploy with the model id changed |
| `04_expert_parallelism_on_two_gpus` | a per-GPU roofline and an α-β link (simulated); bundled `vllm bench serve` results (illustrative) | T2: TP, TP + EP and DP + EP in vLLM | Kaggle 2×T4 (PCIe, $0) | layer 02's `l4x2` pool (`g2-standard-24`, 2 × L4) via `deploy/gke` |
| `05_moe_on_a_small_gpu` | the sizing arithmetic (simulated); two start-up logs (illustrative) | T1: `--cpu-offload-gb` or a 4-bit checkpoint | Colab or Kaggle T4 (16 GB); a 24 GB L4 or RTX 4090 for Qwen3-30B-A3B with 4-bit experts | — |
| [`deploy/any-gpu`](00-foundations/mixture-of-experts/moe-lab/deploy/any-gpu/) | `DRY_RUN=1` | T1/T2 | `serve_moe.sh` (Docker or pip) on one GPU with offload or two in any layout, `bench_layouts.sh`; Colab, Kaggle and rented-GPU recipes | — |
| [`deploy/gke`](00-foundations/mixture-of-experts/moe-lab/deploy/gke/) | schema checks offline | T3 | — | Qwen1.5-MoE-A2.7B with `--enable-expert-parallel` on layer 02's `l4x2` pool, benchmarked from a CPU Job; no Terraform here: the cluster is layer 02's [`deploy/gcp/terraform`](02-cuda-nccl-runtime/cuda-and-nccl/cuda-nccl-lab/deploy/gcp/terraform/) |

### 00 · [`thinking-lab`](00-foundations/rl-and-thinking-models/thinking-lab/)

| Notebook or target | T0 path | Real run | Cheapest real option | GCP (T3) |
|---|---|---|---|---|
| `01_grpo_on_a_tiny_transformer` | torch on a CPU trains a tiny transformer with SFT then GRPO (a real run, about a minute); without torch, a recorded run (illustrative) | T1 only makes it faster | — | — |
| `02_a_thinking_model_on_one_gpu` | bundled responses in vLLM's format (illustrative) and an in-process fake server (simulated) | T1: `vllm serve Qwen/Qwen3-0.6B --reasoning-parser qwen3` | Colab or Kaggle T4 (`--dtype half`) | the 04 serving lab's Cloud Run (one L4, scale to zero) or GKE deploy with Qwen3-4B and a reasoning parser, via `deploy/gcp` |
| `03_test_time_compute_for_real` | a bundled table of the simulated model's outcomes (illustrative) | T1: n samples per problem from a real thinking model — a few thousand requests, tens of minutes on a T4 `(verify)` | Colab or Kaggle T4 | — |
| `04_serving_thinking_models` | the fake vLLM and the engine emulator (simulated) | T1: ITL, KV usage, preemptions and cached tokens on a real engine | Colab or Kaggle T4; a 24 GB GPU for Qwen3-4B | as for 02 |
| `05_rl_rollouts_with_an_engine` | the same bookkeeping on the tiny transformer's rollouts | T1: vLLM generates the rollouts for `Qwen/Qwen2.5-0.5B-Instruct`, transformers takes one GRPO step | Colab or Kaggle T4 (the fit in 15 GB is `(verify)`); a 24 GB GPU with room | — |
| [`deploy/any-gpu`](00-foundations/rl-and-thinking-models/thinking-lab/deploy/any-gpu/) | `DRY_RUN=1` | T1 | `serve.sh` (Docker or pip), `rl_step.sh`; Colab/Kaggle T4 and 24 GB recipes, RunPod/Vast notes | — |
| [`deploy/gcp`](00-foundations/rl-and-thinking-models/thinking-lab/deploy/gcp/) | the tfvars example and the manifests checked offline by the lab's tests | T3 | — | the 04 serving lab's Cloud Run Terraform or GKE manifests set up for a thinking model (longer request timeout, lower concurrency); no Terraform here |

### 00 · [`distill-lab`](00-foundations/distillation/distill-lab/)

| Notebook or target | T0 path | Real run | Cheapest real option | GCP (T3) |
|---|---|---|---|---|
| `01_kd_on_a_tiny_transformer` | torch on a CPU trains a tiny teacher and four students (a real run, a few minutes); without torch, a recorded run (illustrative) | T1 only makes it faster | — | — |
| `02_teacher_data_and_a_real_student` | the teacher-data pipeline against the lab's fake teacher (simulated) and a tiny student trained with torch on a CPU; the T4 memory plans are a calculator's (predicted) | T1: `vllm serve Qwen/Qwen2.5-1.5B-Instruct` writes the data, then SFT and logit KD of `Qwen/Qwen2.5-0.5B-Instruct` with TRL on the same card | Colab or Kaggle T4 (`--dtype half`; the training fits are `(verify)`) | the 04 serving lab's Cloud Run (one L4, scale to zero) or GKE deploy serving a larger teacher, via `deploy/gcp` |
| `03_distilling_reasoning_traces_for_real` | 160 bundled traces from the fake thinking teacher (simulated, illustrative) and a tiny budget-aware run with torch | T1: traces from `Qwen/Qwen3-1.7B` or `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` with `--reasoning-parser`, then SFT of `Qwen/Qwen3-0.6B` | Colab or Kaggle T4 | — |
| `04_a_distilled_draft_in_vllm` | the tiny models as target and drafts, acceptance computed from their distributions with torch; a bundled pair of `/metrics` scrapes, synthetic at α = 0.7 | T1: `Qwen/Qwen3-4B` with a `Qwen/Qwen3-0.6B` draft, off the shelf and distilled, under `--speculative-config` | a 24 GB L4 or RTX 4090 | — |
| `05_is_the_student_worth_it` | roofline serving costs (predicted), accuracy from the fake teacher and student (simulated), agreement from notebook 01's recorded run (illustrative) | T1: output tokens per second from a real vLLM's `/metrics`; lm-eval accuracies | Colab or Kaggle T4 | the teacher deploy of 02, judged by tokens per second and $/M tokens |
| [`deploy/any-gpu`](00-foundations/distillation/distill-lab/deploy/any-gpu/) | `DRY_RUN=1` | T1 | `serve_teacher.sh` (Docker or pip), `train_student.sh`, `serve_with_draft.sh`; Colab/Kaggle T4 and 24 GB recipes, RunPod/Vast notes | — |
| [`deploy/gcp`](00-foundations/distillation/distill-lab/deploy/gcp/) | the tfvars example checked offline by the lab's tests | T3 | — | the 04 serving lab's Cloud Run Terraform with a teacher's settings (`Qwen/Qwen2.5-7B-Instruct`, `--max-logprobs 20`, concurrency 64 for a batch job), or its GKE manifest with `--max-logprobs=20`; no Terraform here |

### 01 · [`gpu-bench-lab`](01-hardware-gpu-fabric/roofline-and-fabric/gpu-bench-lab/)

| Notebook or target | T0 path | Real run | Cheapest real option | GCP (T3) |
|---|---|---|---|---|
| `01_measure_your_roofline` | the numpy backend measures your CPU's roofline (a real measurement) | T1: GEMM sweep by size and dtype | Colab T4 (fp32 and fp16 only); a 4090 for bf16 and FP8 | the L4 Spot VM |
| `02_memory_bandwidth_and_transfers` | CPU copy/scale/add/triad | T1: device bandwidth, pinned vs pageable host↔device | Colab T4 | the L4 Spot VM |
| `03_multi_gpu_topology_and_p2p` | parses bundled `nvidia-smi topo -m` sample output | T2: P2P bandwidth | Kaggle 2×T4 (PCIe, \$0); 2× A100/H100 SXM for NVLink (~\$2–10/hr) | `a2-highgpu-2g` (A100, NVLink; \$4.41/hr on Spot; quota is hard) |
| `04_weights_loading_and_cold_start` | disk and safetensors load throughput on your machine | T1: load into GPU memory | Colab T4 | the L4 Spot VM, with `max_run_duration` |
| [`deploy/any-gpu`](01-hardware-gpu-fabric/roofline-and-fabric/gpu-bench-lab/deploy/any-gpu/) | — | T1/T2 | Docker `--gpus all` or plain pip; notes for Colab, Kaggle, RunPod, Vast.ai, Lambda | — |
| [`deploy/gcp/terraform`](01-hardware-gpu-fabric/roofline-and-fabric/gpu-bench-lab/deploy/gcp/terraform/) | `terraform validate` and `plan` offline | T3 | — | the whole suite on a Spot L4 VM with `max_run_duration`, results uploaded to a bucket; `a2-highgpu-2g` for NVLink |

### 02 · [`cuda-nccl-lab`](02-cuda-nccl-runtime/cuda-and-nccl/cuda-nccl-lab/)

| Notebook or target | T0 path | Real run | Cheapest real option | GCP (T3) |
|---|---|---|---|---|
| `01_kernels_in_the_simulator` | Numba's CUDA simulator (`NUMBA_ENABLE_CUDASIM=1`): correctness, not speed | — | — | — |
| `02_memory_bound_kernels_on_a_real_gpu` | the same kernels in the simulator | T1: timings against the roofline | Colab T4 | an L4 node |
| `03_collectives_with_torch_distributed` | the `pipes` backend (a real ring all-reduce across OS processes, no torch) or `gloo`: real semantics and real CPU timings | T2: the `nccl` backend | Kaggle 2×T4 | 2-GPU Job on `g2-standard-24` (2× L4, PCIe) |
| `04_busbw_and_the_alpha_beta_fit` | fits bundled `all_reduce_perf` sample output (illustrative), or your own `pipes`/gloo sweep | T2: nccl-tests | Kaggle 2×T4; an NVLink box for the contrast | nccl-tests Job on `g2-standard-24` |
| `05_how_a_container_sees_a_gpu` | runs in any Linux container and explains what is missing | T1 | any GPU notebook or container: Colab, Kaggle, RunPod, Vast.ai | `nvidia-smi` smoke Job on GKE |
| `06_gpu_sharing_and_dcgm_on_gke` | MIG placement packer and DCGM-exporter sample metrics | T1/T2 on a GPU VM (dcgm-exporter in Docker, MIG and MPS by hand); T3 | a Lambda or GCP GPU VM for MIG (A100/H100) | L4 Spot pool, optional time-sharing pool; the A100 MIG pool is off by default |
| [`deploy/any-gpu`](02-cuda-nccl-runtime/cuda-and-nccl/cuda-nccl-lab/deploy/any-gpu/), [`deploy/gke`](02-cuda-nccl-runtime/cuda-and-nccl/cuda-nccl-lab/deploy/gke/) | — | T1/T2, T3 | Docker commands, nccl-tests build and run, the Kaggle 2×T4 recipe | smoke, CUDA sample, 2-GPU nccl-tests, MIG and time-sharing manifests |
| [`deploy/gcp/terraform`](02-cuda-nccl-runtime/cuda-and-nccl/cuda-nccl-lab/deploy/gcp/terraform/) | `terraform validate` and `plan` offline | T3 | — | the GKE cluster the `deploy/gke` Jobs run on (§5.4) |

### 03 · [`k8s-gpu-lab`](03-kubernetes-gpu/gpu-scheduling/k8s-gpu-lab/)

No GPU is needed for any layer-03 notebook: the scheduler sees a GPU as an integer resource. Fake capacity cannot
show the device plugin injecting a real device, driver installation or DCGM — `deploy/gpu-vm` (T1) shows the first,
layer 02 the rest.

| Notebook or target | T0 path | Real run | Cheapest real option | GCP (T3) |
|---|---|---|---|---|
| `01_manifests_and_the_linter` | typed manifest builders and the GPU pod-spec linter | — | — | — |
| `02_kind_with_fake_gpus_and_kueue` | without a cluster, a bundled mini-simulator predicts outcomes and prints the commands | T0 + Docker: kind with fake GPUs, Kueue v0.19.6, JobSet, LWS | a laptop with Docker | — |
| `03_why_is_my_pod_pending` | bundled `kubectl get pod -o json` and event fixtures | any cluster | kind | GKE |
| `04_gke_pools_dws_and_computeclasses` | plan and inspect offline | T3 | — | zonal GKE, L4 Spot pool 0→N, optional flex-start queued-provisioning pool, ComputeClass fallbacks, the Kueue ProvisioningRequest admission check, GCS FUSE weights |
| [`deploy/kind`](03-kubernetes-gpu/gpu-scheduling/k8s-gpu-lab/deploy/kind/) | — | T0 + Docker | a laptop with Docker: the real kube-scheduler, Kueue, JobSet and LWS against fake `nvidia.com/gpu` capacity, optionally hundreds of KWOK nodes | — |
| [`deploy/gpu-vm`](03-kubernetes-gpu/gpu-scheduling/k8s-gpu-lab/deploy/gpu-vm/) | — | T1 | any GPU VM you control (Lambda, a GCP L4 Spot VM): k3s plus the real NVIDIA device plugin, optional time-slicing; not a container pod (RunPod, Vast.ai) | — |
| [`deploy/gcp/terraform`](03-kubernetes-gpu/gpu-scheduling/k8s-gpu-lab/deploy/gcp/terraform/), [`deploy/gke`](03-kubernetes-gpu/gpu-scheduling/k8s-gpu-lab/deploy/gke/) | `terraform validate` and schema checks offline | T3 | — | the cluster and manifests above (§5.4) |

### 04 · [`vllm-serving-lab`](04-inference-engine/serving-engine/vllm-serving-lab/)

| Notebook or target | T0 path | Real run | Cheapest real option | GCP (T3) |
|---|---|---|---|---|
| `01_size_before_you_serve` | sizing from bundled `config.json` samples | — | — | — |
| `02_serve_and_measure` | `fakeserver.py`: an OpenAI-compatible server emulating vLLM timing and metrics (simulated) | T1: `vllm serve` with a 0.5–2B model | Colab or Kaggle T4: fp16 only (`--dtype half`), Triton attention backend | vLLM on a GKE L4 pool (`deploy/gcp/gke`) |
| `03_knobs_and_tradeoffs` | the fake server | T1; exercise 3.6 (tensor parallelism) T2 | T4; a 4090 or L4 for larger batches; Kaggle 2×T4 for 3.6 | — |
| `04_prefix_caching_for_agents` | the fake server's prefix-cache emulation | T1 | T4 | — |
| `05_speculation_and_quantization_in_vllm` | simulated | T1; FP8 needs compute capability 8.9+ | a 4090 (RunPod, Vast.ai) or a GCP L4 Spot VM; a T4 for n-gram speculation and weight-only INT4/INT8 | — |
| `06_deploy_on_cloud_run_gpu` | render and inspect the Terraform and the `gcloud run deploy` equivalent offline | T3 | — | Cloud Run with an L4, per-second billing, scale to zero |
| [`deploy/any-gpu`](04-inference-engine/serving-engine/vllm-serving-lab/deploy/any-gpu/) | — | T1 | `vllm/vllm-openai` as the pod image on RunPod or Vast.ai; the Colab/Kaggle T4 recipe (fp16, Triton attention, compute capability 7.5 minimum) | — |
| [`deploy/gcp/cloud-run`](04-inference-engine/serving-engine/vllm-serving-lab/deploy/gcp/cloud-run/), [`deploy/gcp/gke`](04-inference-engine/serving-engine/vllm-serving-lab/deploy/gcp/gke/) | `DRY_RUN=1`, `terraform validate` and schema checks offline | T3 | — | Cloud Run with an L4 scaling to zero; a vLLM Deployment on a GKE L4 pool (§5.4) |
| [`vllm-internals`](04-inference-engine/vllm-internals/README.md) notebook, [FlashAttention deep dive](04-inference-engine/flash-attention/flash-attention-deep-dive.md) notebook | standard library or numpy: the whole notebook | T1 to watch vLLM's metrics and logs, or to time attention kernels | Colab or Kaggle T4 | — |

### 04 · [`quant-lab`](04-inference-engine/quantization/quant-lab/)

| Notebook or target | T0 path | Real run | Cheapest real option | GCP (T3) |
|---|---|---|---|---|
| `01_quantize_a_checkpoint` | the bundled tiny Llama quantized with the lab's numpy recipes, written as a compressed-tensors checkpoint and read back | T1: llm-compressor on `Qwen/Qwen2.5-0.5B-Instruct` | Colab or Kaggle T4 | — |
| `02_serve_and_compare_schemes` | a roofline emulator and a fake OpenAI-compatible server (simulated) | T1: `vllm serve` with FP16, INT4 and FP8 checkpoints | a T4 for INT4 (fp16) and INT8 W8A8; an RTX 4090 or L4 for FP8 | a quantized model on the serving lab's Cloud Run (one L4, scale to zero) or GKE, via `deploy/gcp` |
| `03_measure_the_accuracy_cost` | an offline mini-eval on the bundled model; lm-eval sample output (illustrative) | T1: `lm_eval` against a checkpoint or a running server | Colab or Kaggle T4 | — |
| `04_kv_cache_quantization_in_vllm` | the serving lab's memory model, reproduced; per-step times simulated; a bundled startup log (illustrative) | T1 on Ada or newer: `--kv-cache-dtype fp8` | an RTX 4090 or L4 (a T4 has no FP8 KV backend) | — |
| `05_fp4_and_the_blackwell_path` | calculators and emulation (simulated; datasheet peaks `(verify)`) | T1 on one Blackwell GPU with CUDA 12.8+ | a rented B200 or RTX PRO 6000 `(verify)` | a `g4-standard-48` VM or Cloud Run, both with the RTX PRO 6000; the lab has no Terraform variables for either `(verify)` |
| [`deploy/any-gpu`](04-inference-engine/quantization/quant-lab/deploy/any-gpu/) | `DRY_RUN=1` | T1 | `compress.sh` (llm-compressor in its own virtualenv), `serve.sh` per scheme; the Colab/Kaggle T4 INT4 recipe; RunPod or Vast.ai 4090 or L4 for FP8 | — |
| [`deploy/gcp`](04-inference-engine/quantization/quant-lab/deploy/gcp/) | `DRY_RUN=1`; the tfvars validated against the serving lab's Terraform | T3 | — | the serving lab's Cloud Run service or GKE Deployment with a quantized model; no Terraform here |

### 05 · [`inference-gateway-lab`](05-orchestrator/serving-orchestration/inference-gateway-lab/)

| Notebook or target | T0 path | Real run | Cheapest real option | GCP (T3) |
|---|---|---|---|---|
| `01_router_in_process` | the router in front of in-process fake backends | — | — | — |
| `02_scorer_weights_and_hot_prefixes` | the same, with a shared-prefix agentic load | — | — | — |
| `03_autoscaling_recommender` | HPA recommendations from scraped fake metrics, and the generated manifests | T3 to apply them | — | an HPA on a Managed Prometheus metric |
| `04_local_stack_with_llm_d` | without Docker, a labelled fallback and the commands to run | T0 + Docker: compose (three simulated backends, the router, Prometheus) or kind (llm-d Router standalone with Envoy and `llm-d-inference-sim`); T1/T2: the lab router in front of real vLLM replicas | a laptop with Docker; for real backends, Colab or Kaggle T4 via [`deploy/any-gpu`](05-orchestrator/serving-orchestration/inference-gateway-lab/deploy/any-gpu/) | — |
| `05_gke_inference_gateway` | plan and inspect offline | T3 | — | GKE with the Gateway API, a proxy-only subnet, an L4 Spot pool 0→N, InferencePool v1 with the endpoint picker, a `gke-l7-regional-external-managed` Gateway, InferenceObjective priorities |
| [`deploy/local`](05-orchestrator/serving-orchestration/inference-gateway-lab/deploy/local/), [`deploy/kind`](05-orchestrator/serving-orchestration/inference-gateway-lab/deploy/kind/) | — | T0 + Docker | a laptop with Docker | — |
| [`deploy/gcp/terraform`](05-orchestrator/serving-orchestration/inference-gateway-lab/deploy/gcp/terraform/), [`deploy/gke`](05-orchestrator/serving-orchestration/inference-gateway-lab/deploy/gke/) | Terraform `validate` and CRD schema checks offline | T3 | — | ~\$0.16/h with the GPU pool at 0, ~\$0.58/h with one L4 Spot node `(verify)` (notebook 05 computes ~\$0.44/h, at its September Spot price); `deploy/gke` keeps one L4 node while installed |

### 06 · [`gateway-lab`](06-gateway/llm-gateway/gateway-lab/)

No notebook needs a GPU: each runs the real gateway over localhost HTTP in front of fake providers, whose latencies
and token counts are simulated and labelled so. T1 puts one real vLLM behind the same gateway, which turns TTFT,
inter-token latency, `cached_tokens` and the ledger's reconciliation into measurements; T3 points the gateway at the
04 and 05 labs' Google Cloud deploys and adds no infrastructure of its own.

| Notebook or target | T0 path | Real run | Cheapest real option | GCP (T3) |
|---|---|---|---|---|
| `01_a_gateway_over_http` | the gateway and two fake providers in one process over localhost HTTP: a virtual key, the pipeline, both dialects' streams, the usage chunk injected upstream and stripped for the client, GenAI spans read back — upstream timings simulated | T0 + Docker: the same three processes in compose (`GWLAB_URL`); T1: vLLM as one of the providers (`GWLAB_VLLM_URL`) | a laptop with Docker; Colab or Kaggle T4 for vLLM | — |
| `02_outages_fallbacks_and_breakers` | scripted faults behind the real gateway — 503, 429, a stall before the first byte, an error or a reset mid-stream — with breakers and chain availability read off the decision log (simulated timings) | T1: stop vLLM mid-run and watch the chain move to the fallback (opt-in) | Colab or Kaggle T4 | — |
| `03_semantic_cache_vs_the_prefix_cache` | the exact and semantic caches are real (sqlite3 + numpy); the engine's prefix cache is emulated by the fake provider (16-token blocks, `cache_salt` on the first block) and its TTFT saving simulated | T1: `cached_tokens` measured on vLLM started with `--enable-prompt-tokens-details` | Colab or Kaggle T4 | — |
| `04_streaming_limits_metering_and_chargeback` | tenants against fake providers with their own tokens-per-minute limits, the rate-limit minute compressed to 2 s; timings and token counts simulated | T1: the ledger reconciled with vLLM's `usage` and its `/metrics` counters | Colab or Kaggle T4 | — |
| `05_guardrails_and_mcp_authorization_over_http` | a regex guardrail with a simulated check time, a provider key rotated under load, a fake authorization server and MCP server over localhost; DPoP proofs ES256 with the `dpop` extra (`cryptography`), else a labelled HMAC stand-in | — | — | — |
| [`deploy/local`](06-gateway/llm-gateway/gateway-lab/deploy/local/) | `DRY_RUN=1`; without Docker, notebook 01 prints the commands and a bundled sample output (illustrative) | T0 + Docker | a laptop with Docker: the gateway and two fake providers, one failing 30 % of requests | — |
| [`deploy/any-gpu`](06-gateway/llm-gateway/gateway-lab/deploy/any-gpu/) | `DRY_RUN=1` | T1 | `serve.sh` (pip) or compose: `vllm/vllm-openai:v0.30.0` with `--enable-prompt-tokens-details` behind the gateway and a fake fallback; Colab or Kaggle T4, or a rented 24 GB GPU for the ~2 GPU-hours of notebooks 01–04 | — |
| [`deploy/gcp`](06-gateway/llm-gateway/gateway-lab/deploy/gcp/) | a README, no Terraform; its links and the vLLM pin are checked offline | T3 | — | the gateway on Cloud Run (CPU) in front of the 04 lab's Cloud Run or GKE vLLM or the 05 lab's GKE Inference Gateway; the commands are shown, not tested (§5.4) |

### 07 · [`sandbox-lab`](07-application-agent-framework/sandboxed-execution/sandbox-lab/)

No GPU is needed anywhere in this lab: its tiers are T0, T0 + Docker and T3.

| Notebook or target | T0 path | Real run | Cheapest real option | GCP (T3) |
|---|---|---|---|---|
| `01_hardened_containers` | the process sandbox and its attack probes, measured on your machine; the Docker and gVisor rungs print their commands and read bundled verdicts (illustrative) | T0 + Docker: the same probes against a hardened container; gVisor (`runsc`) on Linux | a laptop with Docker; gVisor needs Linux and sudo | — |
| `02_pod_per_execution_on_kind` | manifests validated against Kubernetes 1.34, an offline admission predictor, a simulated cluster that runs the code in the process sandbox | T0 + Docker: kind with restricted Pod Security, default-deny NetworkPolicy and the admission policy (no gVisor) | a laptop with Docker | — |
| `03_egress_proxy_and_secret_brokering` | the proxy, a stand-in upstream and a sandbox in-process over a Unix socket — real, not simulated | — | — | — |
| `04_an_agent_with_a_sandbox_tool` | a scripted model, the process sandbox and the proxy, in-process | — | — | — |
| `05_gke_sandbox_with_gvisor` | the Terraform read as text, the manifests validated, pool size and cost per execution computed | T3 | — | zonal GKE with private nodes and no NAT, a GKE Sandbox (gVisor) Spot pool from zero (§5.4) |
| [`deploy/docker`](07-application-agent-framework/sandboxed-execution/sandbox-lab/deploy/docker/), [`deploy/kind`](07-application-agent-framework/sandboxed-execution/sandbox-lab/deploy/kind/) | `DRY_RUN=1` | T0 + Docker | a laptop with Docker | — |
| [`deploy/gcp/terraform`](07-application-agent-framework/sandboxed-execution/sandbox-lab/deploy/gcp/terraform/), [`deploy/gke`](07-application-agent-framework/sandboxed-execution/sandbox-lab/deploy/gke/) | Terraform `validate` and `kubernetes-validate` offline; `python3 -m sandboxlab gke-review` | T3 | — | the cluster in §5.4 |

### 07 · [`memory-lab`](07-application-agent-framework/agent-memory/memory-lab/)

No notebook needs a GPU: each runs at T0 on a scripted model, the hashing embedder and a fake OpenAI-compatible
server, and says which of its numbers are computed, simulated or measured. T1 swaps in a small chat model with tool
calls and a real embedder, which turns the answers, the embeddings and the cached-token counts into measurements
(prefill times stay a roofline estimate, dollars a price table); the T3 path is printed commands.

| Notebook or target | T0 path | Real run | Cheapest real option | GCP (T3) |
|---|---|---|---|---|
| `01_a_memory_store_on_sqlite` | SQLite with FTS5 and float32 vectors in one file: hybrid search, `bm25()` by hand, a purge checked on the bytes of the file — real, not simulated; the pgvector section shows sample output in the documented format (illustrative) | T0 + Docker: the same store on Postgres + pgvector | a laptop with Docker (`deploy/local/up.sh --pgvector`, then `pip install "psycopg[binary]"`) | — |
| `02_a_memory_service_and_an_agent` | the memory service over HTTP on localhost and the 07.1 loop with a scripted model that calls `remember` / `recall` / `forget` | T1: a small chat model with tool calls on vLLM | Colab or Kaggle T4 | the model on the serving lab's Cloud Run GPU service (`deploy/gcp`) |
| `03_memory_layouts_and_the_prefix_cache` | the fake server's block-hash prefix cache (simulated): cached tokens per turn for three memory layouts, prefill time from a roofline model, dollars from a price table | T1: `usage.prompt_tokens_details.cached_tokens` measured on vLLM | Colab or Kaggle T4 | as for 02 |
| `04_consolidation_as_a_scheduled_job` | the job on SQLite with a lease, checkpoints, a crash and a resume — real | T3: the printed commands, run by you | — | a Cloud Run job on a weekly Cloud Scheduler trigger, the store on Cloud SQL for PostgreSQL with pgvector `(verify)` (§5.4) |
| `05_evaluate_forget_and_audit` | the planted-facts harness with the scripted model and the hashing embedder (computed, reproducible), a forget checked on disk, the audit trail | T1: a real embedder on the paraphrase subset | Colab or Kaggle T4 (an embedder on vLLM's pooling runner, beside the chat model) | — |
| [`deploy/local`](07-application-agent-framework/agent-memory/memory-lab/deploy/local/) | `DRY_RUN=1`; without Docker `up.sh` prints the commands | T0 + Docker | a laptop with Docker: the memory service, the fake model server and optional Postgres + pgvector | — |
| [`deploy/any-gpu`](07-application-agent-framework/agent-memory/memory-lab/deploy/any-gpu/) | `DRY_RUN=1` on the serving lab's `serve.sh` | T1 | the serving lab's `serve.sh` with tool calling and `--enable-prompt-tokens-details`, and an embedder on the pooling runner; Colab/Kaggle T4 or a rented 24 GB GPU | — |
| [`deploy/gcp`](07-application-agent-framework/agent-memory/memory-lab/deploy/gcp/) | `python3 -m memlab gcp-commands` prints the commands | T3 | — | consolidation as a Cloud Run job on Cloud Scheduler, the model on the serving lab's Cloud Run GPU; no Terraform here (§5.4) |

### The other topics in 00, 01, 04, 06 and 07

| Labs | Tier | Notes |
|---|---|---|
| 00 transformers, capacity planning, model landscape; 01 gpu-primer and gpu-deployment exercises; 04 kv-cache, paged-attention, flash-attention (practice and deep-dive notebooks) | T0 | numpy and matplotlib; the transformer walkthrough notebooks and both kv-cache notebooks use CPU PyTorch (preinstalled on Colab) |
| 06 identity labs, scaling labs | T0 | `agentic-identity-gcp-lab`'s Terraform is an optional T3 step; their Mistral provider paths (the scaling lab's fleet backend, the identity core's Mistral file) run fully offline on scripted, simulated or fake clients; a `MISTRAL_API_KEY` only switches on live calls (per-token cost, no GPU) and un-skips one test |
| 07 agent labs, durable labs (`lra-core`, `lra-gcp`), retrieval labs | T0 | Gemini, Mistral, Anthropic or OpenAI keys are optional; `rag-from-scratch` embeds with a hashing embedder at T0 (labelled; not semantic, so its retrieval numbers are illustrative) and, with torch installed (T0 + torch, or Colab), with the ~90 MB `all-MiniLM-L6-v2` model on CPU — `sentence-transformers` pulls in torch, a multi-GB install; the durable labs' GCP deploys are optional T3 steps, and `lra-gcp`'s ADK 2 path (the `adk` extra, ~220 MB, 2026-09-26 `(verify)`) is optional |

---

## 7. Planning paid sessions

GPU time is cheapest when the T0 work is already done and several labs share one session.

| Session | Hardware | Cost | Run |
|---|---|---|---|
| A · one GPU | Colab or Kaggle T4; a rented 4090 or a GCP L4 Spot VM when you need FP8 | \$0, or ~\$0.35–0.9/hr | 01 lab 01, 02, 04 · 02 lab 02, 05 · 04 lab 02–05 and the vllm-internals observations · 05 lab 04 with one real vLLM backend · 00 MoE lab 02, 03, 05 · 00 thinking lab 02–05 · 00 distillation lab 02–05 (04 on a 24 GB card) · 04 quantization lab 01–04 (04 needs FP8) · 06 gateway lab 01–04 (one vLLM behind the gateway, a fake fallback) · 07 memory lab 02, 03, 05 (a chat model with tool calls and an embedder side by side) |
| B · two GPUs over PCIe | Kaggle 2×T4 | $0 | 01 lab 03 · 02 lab 03, 04 (and the nccl-tests recipe) · 04 lab exercise 3.6 (tensor parallelism) · 05 lab 04 with two vLLM replicas · 00 MoE lab 04 (tensor vs expert parallelism) |
| C · NVLink | 2× A100 or H100 SXM on RunPod, Vast.ai or Lambda, about an hour; or `a2-highgpu-2g` on GCP if you hold the quota | ~\$2–10 (2× A100 SXM on RunPod Secure 2 × \$2.19 = \$4.38; 2× H100 SXM 2 × \$4.39 = \$8.78 there, \$9.58 on Lambda); on GCP \$4.00 with flex-start, \$4.41 on Spot | session B again, to compare P2P and busbw with PCIe; optionally a vLLM run with `--tensor-parallel-size 2` to see the all-reduce cost in ITL |
| D · GCP, one lab at a time | each lab's Terraform | GPU at the Spot price (one L4 \$0.42/h) plus the cluster or load-balancer overhead: 01 ~\$0.42/h; 04 Cloud Run ~\$1.42/h while an instance exists; 03 ~\$0.23/h idle (cluster fee included) + \$0.42/h per L4 node = ~\$0.65/h; 05 ~\$0.16/h (fee covered by the free tier) + \$0.42/h = ~\$0.58/h; the 2 × L4 node of 02 and the MoE lab \$1.20/h plus the cluster `(verify)` | 01 VM suite · 04 Cloud Run (also with a quantized, thinking or teacher model) · 02, 03, 05 on GKE (the MoE lab's EP Deployment rides on 02's) · 06 gateway on Cloud Run in front of 04's or 05's vLLM (the upstream's GPU is the bill) · 07 GKE Sandbox (no GPU) · 07 memory lab's consolidation job (printed commands; Cloud SQL bills while it exists); destroy before starting the next |
| E · Blackwell | one rented B200 or RTX PRO 6000 `(verify)` | RTX PRO 6000: \$1.78/h on Spot or \$2.25/h with flex-start as `g4-standard-48`, ~\$2.49/h on RunPod, ~\$3.19/h on Cloud Run; B200: \$7.99/h (Lambda, RunPod) `(verify)` | 04 quantization lab 05 (NVFP4 W4A4) |

---

## 8. Cost-safety habits

**Before a session**

- Finish the T0 path first, and write down the commands and the numbers you expect; the paid session only measures.
- GCP: create a budget with alerts at 50, 90 and 100 % on the billing account. An alert does not stop spending.

```bash
gcloud billing budgets create --billing-account=XXXXXX-XXXXXX-XXXXXX \
  --display-name="learning-labs" --budget-amount=20USD \
  --threshold-rule=percent=0.5 --threshold-rule=percent=0.9 --threshold-rule=percent=1.0
```

- A budget can also carry a **spend cap** (GA in the Cloud Billing release notes of 2026-10-13, announced on
  2026-10-30), which pauses the pay-as-you-go use of one service in one project at a monthly limit and deletes nothing.
  It covers "eligible services" only: at GA the guide lists the Gemini API, the Gemini platform, Cloud Run and Cloud Run
  functions, not Compute Engine or GKE `(verify)`. Provisioned Throughput is never halted. So a cap suits the 04 lab's
  Cloud Run service, but do not count on it to stop a GPU VM or node: use the auto-stop below.
- Keep secrets out of git — the repo is public. Hugging Face tokens go in environment variables or Secret Manager,
  never in a notebook. Before your first commit in a deploy directory, confirm that `terraform.tfvars` and state are
  ignored: `git check-ignore -v deploy/gcp/terraform/terraform.tfvars`.

**During a session**

- Give every VM an end: `scheduling.max_run_duration` with `instance_termination_action = "DELETE"` in Terraform, or
  `--max-run-duration=2h --instance-termination-action=DELETE` on `gcloud compute instances create`. GKE node pools
  have `node_config.max_run_duration` too.
- Prefer scale-to-zero: Cloud Run `min_instance_count = 0`; GKE GPU pools with a minimum of 0 nodes. A Deployment
  with one replica keeps a GPU node alive: `kubectl scale deployment/<name> --replicas=0` when you are done.
- Save results as you go (the layer 01 VM uploads its JSON to GCS), since Spot can end the session at any moment.
- On RunPod and Vast.ai, end the script by stopping or destroying the instance through the provider's CLI
  (`runpodctl`, `vastai`) `(verify the commands)`, so a finished run does not sit idle.

**After a session**

- `terraform destroy` in the directory that holds the state. Do not delete the state before destroying.
- Sweep for leftovers:

```bash
gcloud compute instances list
gcloud compute disks list --filter="-users:*"     # unattached disks, e.g. from PVCs
gcloud compute addresses list
gcloud compute forwarding-rules list
gcloud container clusters list
gcloud run services list
gcloud storage buckets list
```

- RunPod: *terminate* the pod, not just stop it, and delete network volumes you no longer need. Vast.ai: *destroy*
  the instance. Lambda: terminate the instance and delete unused persistent storage. Modal: check that no deployed
  app keeps containers warm (`modal app stop <app>` `(verify)`). Colab and Kaggle: end the runtime or session to save
  quota.
- Last resort on GCP: shut the lab's project down (`gcloud projects delete <project>`); billing for it stops, and
  the project can be restored for a limited period `(verify)`.

---

## 9. Verify list — 2026-12-27

*Rebuilt on 2026-12-27; the first list was of 2026-09-26, with the Distill lab row added on 2026-09-27. Prices of Google
Cloud come from its price pages. Google's documentation site was opened later the same day. The Cloud Run limits, the T4
end-of-support date, the stage of the G4 parts of one GPU, the Ironwood GA date, the services of a spend cap, calendar
mode's limits, the version for cluster scale to zero and the `MICROVM` stage were read there; other limits and quotas
still come from search extracts: check those first. A price read on a Google page is listed because it moves, not
because it is unread. The labs keep their September pins, except layer 05's llm-d Router (now v1.1.0), and nobody ran a
GPU, cluster or cloud path on 2026-12-27.*

| Item | Value used here | Where it matters |
|---|---|---|
| Colab free tier | T4 16 GB; no published quota, not guaranteed; ~12 h sessions; paid tiers' GPUs | §3.2, T1 |
| Kaggle | 2×T4, ~30 GPU-h/week; the P100 retired on 2026-09-15 (search extract); Internet setting needs a verified account; P2P between the two T4s | §3.3, T1/T2 |
| RunPod | Community / Secure: RTX 4090 ~\$0.34 / \$0.89, A100 SXM \$1.39 / \$2.19, H100 SXM \$2.69 / \$4.39, H100 PCIe \$2.89 (search extracts of RunPod's pages, the H100 SXM one dated 2026-12-09, and aggregators; a price catalogue last updated on 2026-11-10 still has \$1.79 for the A100, \$3.99 for the H100 SXM and \$2.49 for the RTX PRO 6000); per-second billing; NVLink pods; stopped pods bill volume storage; `runpodctl` | §4, §5.3, §8 |
| Vast.ai | medians: RTX 4090 ~\$0.45/hr, A100 80 GB ~\$0.74–1.14/hr, H100 ~\$3.3–3.5/hr (from \$1.73) (aggregators); billing granularity; storage billed when stopped; `vastai` | §4, §8 |
| Lambda | A100 40 GB \$1.99/hr, H100 PCIe \$3.79, SXM \$4.89, 2× SXM \$9.58, 8× SXM \$36.72, B200 \$7.99 (catalogue of 2026-12-01); billing granularity; terminate-only; preinstalled stack | §4, §5.3, §7, §8 |
| Modal | $30 of free credit a month (aggregator); per-second billing; GPUs per container; `modal app stop` | §4, §8 |
| GCP billing | Free Trial cannot use GPUs; upgrading keeps credits; trial usable for CPU-only work; no Gemini on the credit for accounts created from 2026-11-16; a spend cap's four services at GA (the Gemini API, the Gemini platform, Cloud Run, Cloud Run functions), one project and one service for each budget, not Compute Engine or GKE | §5.1, §3.1, §8 |
| GCP GPU quota | `GPUS_ALL_REGIONS` plus per-region, per-model metrics; when Spot uses the preemptible metrics; Cloud Run GPU quota; console path; approval times | §5.1 |
| GCP GPU prices (us-central1) | the §5.2 table, from the accelerator and Spot price pages; the T4 with its VM and the regional Spot prices from a price catalogue of 2026-12-24; Spot changes up to once a day; the G4 parts of one GPU (GA from 2026-04-22, Compute Engine release notes) | §5.2 |
| T4 on Google Cloud | end of support on 2027-08-01 (the end-of-support page; announced in the Compute Engine release notes of 2026-09-22) | §2, §5.2 |
| A3 shapes and NICs | on-demand H100 only as `a3-highgpu-8g`; 1g/2g/4g only via Spot or flex-start; ConnectX-7 on A3 Ultra, A4 and A4X, ConnectX-8 on A4X Max, ConnectX-9 on A5X; A5X GA 2026-11-06, reservation only | §5.2 |
| Spot | preemption notice (~30 s; the `--preemption-notice-duration` flag is GA in gcloud since 2026-09-22); separate quota | §5.3 |
| DWS | which of the two price lists applies (§5.3); flex-start run limits (10 minutes to 7 days), the wait and the quota; queued provisioning via ProvisioningRequest; calendar mode's 1–90 days and 87 hours of lead time | §5.3 |
| GKE | \$0.10/h management fee and the \$74.40 monthly credit; automatic driver install from 1.32.2-gke.1297000; GPU node taint; autoscaler scale-down delay; cluster scale to zero from 1.37.1-gke.3020000 (1.37 is the default version on the Rapid channel only); Inference Gateway GatewayClass names; load-balancer pricing; `e2-standard-2` and Autopilot CPU prices | §5.4 |
| Cloud Run GPU | L4 (min 4 vCPU/16 GiB) and RTX PRO 6000 (min 20 vCPU/80 GiB); the per-second prices with and without zonal redundancy; instance-based billing; up to 10 minutes before the scale-in of an idle GPU instance (15 without a GPU); regions; half a GPU (release notes of 2026-11-18) and 12-hour jobs (2026-10-30) in Preview | §5.4 |
| GPU capabilities | the §2 table (memory, bandwidth, compute capability, BF16/FP8, NVLink, MIG incl. RTX PRO 6000); vLLM v0.30.0 minimum compute capability 7.5 and its Triton attention fallback on a T4 (still so in v0.36.0, 2026-12-24); FP8 and INT4/INT8 kernels in the pinned vLLM | §2, §6 |
| TPUs | Ironwood: GA on 2026-03-31 (TPU release notes), availability as Compute Engine VMs, 192 GiB HBM and ~4.6 PFLOPS FP8 per chip, prices; TPU 8t and 8i "coming soon"; `vllm-torchtpu` and vLLM JAX, names and status | §5.5 |
| Tooling | Terraform google provider 8.12.0 with Terraform 1.17.3 validates every root in the repo (most labs pin `>= 8.0`, the identity lab `>= 8.4`, `lra-gcp` `>= 5.30`); the four GKE roots print a deprecation warning for `remove_default_node_pool`; Kueue pinned at v0.19.6 (current: v0.21.2); llm-d Router pinned at v1.1.0; `gcloud billing budgets create` flags; project-deletion recovery window | §6, §8 |
| MoE lab | model ids (`allenai/OLMoE-1B-7B-0924(-Instruct)`, `Qwen/Qwen1.5-MoE-A2.7B` and its GPTQ-Int4, `Qwen/Qwen3-30B-A3B-GPTQ-Int4`, the granite-3.0 MoE models); vLLM v0.30.0 `--enable-expert-parallel`, `--cpu-offload-gb`, `--enable-return-routed-experts`; MXFP4 (gpt-oss) needs compute capability 8.0, so not a T4; PCIe peer bandwidths on Kaggle's 2×T4. From v0.34.0 vLLM sizes the KV cache from measured memory on CUDA, so the smallest `--cpu-offload-gb` can differ | §6 (moe-lab) |
| Thinking lab | model ids (`Qwen/Qwen3-0.6B`, `-1.7B`, `-4B`, `-4B-Thinking-2507`, `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`, `Qwen/Qwen2.5-0.5B-Instruct`); vLLM v0.30.0 `--reasoning-parser` and the `reasoning` response field; TRL 1.14.0 `GRPOConfig` defaults; Qwen3 in fp16 on a T4; the GRPO step's fit in 15 GB; Cloud Run's maximum request timeout. Current releases: vLLM 0.36.0 and TRL 1.20.0, which accepts vLLM only up to 0.35.x; a KV block is 64 tokens by default from vLLM 0.34.0, not 16 | §6 (thinking-lab) |
| Distill lab | model ids and shapes (`Qwen/Qwen2.5-0.5B-Instruct`, `-1.5B-Instruct`, `-7B-Instruct`, `Qwen/Qwen3-0.6B`, `-1.7B`, `-4B`, `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`) and `vocab_size` (151,936 for the small Qwen2.5 and all Qwen3, 152,064 for Qwen2.5-7B and larger); TRL 1.14.0: `GKDTrainer` and `GKDConfig` under `trl.experimental.gkd` (not `from trl import`) and their defaults, the stable `DistillationTrainer`, `bf16` on unless `fp16` is set; vLLM v0.30.0 `--speculative-config` fields (`method`, `model`, `num_speculative_tokens`, `draft_sample_method` defaulting to `"greedy"`), the `draft_model` vocabulary check, the `vllm:spec_decode_*` counter names, `--max-logprobs` default 20; the T4 training fits (full SFT of the 0.5B, logit KD with LoRA and a chunked loss, Qwen in fp16 without NaNs); the prices it prices a student with (H100 ~\$11 on demand and \$3.7 on Spot per GPU-hour, L4 \$0.70: September 2026 inputs, see §5.2 for today's; the 06 lab's API prices of 5 September 2026). To move the pins, move TRL and vLLM together: vLLM 0.34.0 removed `use_heterogeneous_vocab` | §6 (distill-lab) |
| Quantization lab | llm-compressor 0.14.0, compressed-tensors 0.19.0, lm-eval 0.4.13, GPTQModel 7.5.0; current on 2026-12-27: llm-compressor 0.16.0 (other default weight observers), compressed-tensors 0.21.0, GPTQModel 7.15.0; `--quantization fp8` works at vLLM 0.30.0 and raises an error from 0.31.0 (use `fp8_per_tensor`); bitsandbytes and GGUF as out-of-tree plugins; kernel floors (FP8 W8A8 from compute capability 8.9, NVFP4 W4A4 on 10.x–12.x with CUDA 12.8+, INT8 W8A8 not on 10.0+, no FP8 KV backend on 7.5); pre-quantized model ids; Blackwell rental prices | §2, §6 (quant-lab) |
| Gateway lab | the hosted price rows in `gwcore.providers.CATALOGUE` and `gwlab/gateway/metering.py` (dated 2026-09-26; the `gemini-3.8-flash` row of the core is the list price from 2027-01-01) and their context windows; vLLM v0.30.0 behaviour the gateway depends on: `--enable-prompt-tokens-details` for `cached_tokens`, `--enable-force-include-usage` (which also turns on usage in every chunk), `stream_options` rejected without `stream`, `cache_salt` at most 128 characters and salting the first block only, a mid-stream error sent as a `data:` chunk inside an HTTP 200, reasoning text in `reasoning`, `--api-key` guarding only `/v1`, `/v2`, `/inference` and `/cohere`; the OpenTelemetry GenAI names (development stability; the labs keep the v1.41.0 names; `semantic-conventions-genai` v0.1.0, 2026-11-21, released the renames); MCP authorization revision 2026-07-28 (CIMD as SHOULD, dynamic client registration deprecated, the S256 refusal rule, `resource` in both requests, RFC 9207 `iss`); the `x-ratelimit-*` headers (prose docs only; `Retry-After` is in the OpenAPI description); the LiteLLM 1.104.0, Envoy AI Gateway v1.1.0, Kong 3.10.0 and Portkey 1.15.2 feature table (primer §9.2); Cloud Run for a CPU gateway (`--set-secrets`, an ID token for a private upstream, the 60-minute request limit); the T1 model id and image | §5.4, §6 (gateway-lab) |
| Sandboxes | gVisor's install layout and `runsc` release channel; GKE Sandbox `sandbox_config.type = "GVISOR"` (case-sensitive in the provider), which the lab uses, and `"MICROVM"`, accepted from provider 8.8.0 (GA from GKE 1.37.0-gke.4713000, 2026-10-07; x86 nodes with nested virtualization, not E2 or Arm machines, no GPUs); the `gvisor` RuntimeClass GKE creates and its node taint; kind v0.33.0 with node image K8s 1.34.11 and kindnetd's NetworkPolicy enforcement (it fails open); `e2-standard-2` $0.067/h on demand; GKE Sandbox carries no surcharge | §5.4, §6 (sandbox-lab) |
| Memory lab | the `pgvector/pgvector:0.8.6-pg17` image (pgvector 0.8.6: 2,000-dimension index limit, HNSW defaults, filters applied after the index scan) and the pgvector versions Cloud SQL and AlloyDB offer (upstream is at 1.0.0, 2026-12-08, with HNSW iterative scans on by default); vLLM v0.30.0 `--runner pooling` for embeddings (no `--task`), `--enable-auto-tool-choice --tool-call-parser hermes` for tool calls, `--enable-prompt-tokens-details` for `cached_tokens`, `cache_salt` at most 128 characters; SQLite FTS5 `secure-delete` from 3.42.0; Cloud Run jobs and Cloud Scheduler (the v2 `jobs/<job>:run` URI with an OAuth token, the `gcloud run jobs create` flags, whether `roles/run.invoker` suffices); the managed memory services (Memory Bank on Agent Runtime, the former Vertex AI Agent Engine; Amazon Bedrock AgentCore Memory, mem0, Zep, Letta) and what their delete and TTL remove; the T1 chat model and embedder ids, sizes and licences; the price table and a hosted API's 4,096-token caching minimum (scalelab's, dated 2026-09-05) | §5.4, §6 (memory-lab) |
