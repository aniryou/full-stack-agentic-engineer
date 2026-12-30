# The stack on Google Cloud

This page maps the eight layers of the repository to Google Cloud. It names the product that implements each concept,
the stage it is at, the primer section that teaches the mechanism, and the lab folder that deploys it. It is an index,
not a second copy of the primers. Google Cloud is the provider that the primers work through; every concept still runs
at T0, on a laptop or in Colab, with no cloud account.

*Checked 2026-12-27. Product facts carry `(verify)`: stages, limits and prices move; §8 lists what to check first.*

---

## The one-minute version

- **07, agents.** **ADK** 2 is the framework. **Agent Runtime** hosts the agent for you; on **Cloud Run** or **GKE**
  you operate the container. The journal of a durable agent (**Firestore** plus **Cloud Tasks**) is needed on each of
  them.
- **07, sandboxes.** Model-written code runs in **GKE Sandbox** (gVisor, GA) when you must own the policy and the
  network. **Cloud Run sandboxes** need no node pool, but they are in Preview.
- **06, gateway.** Three products share the word. **Agent Gateway** governs which agent calls what, **Apigee** meters
  many apps over many providers, and **GKE Inference Gateway** selects a replica of your own model.
- **05, orchestrator.** **GKE Inference Gateway** is the llm-d router in Gateway mode. It routes on the prefix cache
  and on load, which a plain load balancer cannot see.
- **04, engine.** The engine is the same `vllm serve` everywhere. **Cloud Run** fits one GPU and idle hours; **GKE**
  fits tensor parallelism, Spot and several replicas; **Model Garden** operates the engine for you.
- **03, scheduling.** GKE operates the driver and the device plugin. You install **Kueue** and choose the capacity
  type: **Spot**, **DWS flex-start**, **calendar mode** or a reservation.
- **01 and 02, hardware and runtime.** You choose a machine family, and the GPU, the NVLink domain and the network
  come with it: **G2** for a small replica, **A3** to **A4** for an 8-GPU domain, **A4X** to **A5X** for 72 GPUs.
- **00, models.** You buy tokens (**Gemini** or a managed open model, by the token or as **Provisioned Throughput**)
  or GPU-hours (your own replicas). The break-even is a utilisation, and the primers compute it.
- **What to distrust.** A product name is not a stage, and neither is a command in gcloud or the date of a blog post.
  Several 2026 additions are in Preview, and TPU 8t and 8i are announced only.

---

## 1. How to read this page

**Stages.** The stage decides what a design may depend on:

| Stage | What it means | What a design does with it |
|---|---|---|
| GA | generally available, with the product's normal support terms | may depend on it, after a check of region, version and quota |
| Preview | usable, but limits, prices and APIs can change; often without an SLA | tries it beside a GA path, and names the fallback |
| Announced | Google has described it; you cannot use it yet | mentions it as a direction, never as a component |
| Available, open source, sample | on a price page, in a repository or in a guide, with no launch stage that the check found | treats the version as the contract, and pins it |

**How the facts were checked.** On 2026-12-27 the check read Google Cloud's product, pricing and blog pages, the gcloud
release notes (up to 594.0.0), the changelog of the Terraform provider, and the source of Google's sample repositories.
The documentation site, `docs.cloud.google.com`, could not be opened at first, so 53 claims about a stage, a limit or a
date rested on search extracts. Later the same day the site was opened. Each claim was read on its page and in the
product's release notes, and a script then fetched every cited page again and found each quotation. The tables state
what those pages say. Where a release note dates a launch, the date here is the release note's, and the date of a blog
post is called the announcement. §8 keeps what is still open: two Google pages that disagree, and stages that no page
states. Read every row of the tables as `(verify)`, because the pages change.

**The columns.** *Concept* is the name the primer uses. *On Google Cloud* is the product, with at most one qualifier.
*Learn it here* links the primer section that explains the mechanism. *Run it here* links the deploy folder that uses
the product; "T0 only" means that a notebook covers the concept without the product, and "not in a lab" means that
only the primer does. The rows and stages come from the primers' own "On Google Cloud" sections, which say more about
each.

---

## 2. Names that changed in 2026

Google renamed several products this year, and the APIs kept the old names. Much of the repository's text and code was
written in September, so you will meet both.

| Now | Before | Where you still meet the old name |
|---|---|---|
| **Gemini platform** | Vertex AI; from 2026-04-22, Gemini Enterprise Agent Platform | the API `aiplatform.googleapis.com`, the roles `roles/aiplatform.*`, the Terraform resources `google_vertex_ai_*`, the `vertexai` Python package (deprecated in favour of `agentplatform`, still working), the addresses of the price page and of the release notes, and some documentation pages, which still write "Gemini Enterprise Agent Platform (formerly Vertex AI)" |
| **Agent Runtime** | Vertex AI Agent Engine, Agent Engine | the API resource `ReasoningEngine`, `adk deploy agent_engine`, `agentengine://`, `client.agent_engines` (now `runtimes`) |
| **Sessions**, **Memory Bank** | the same names, under Vertex AI Agent Engine | `VertexAiSessionService` in ADK |
| **Agent Retrieval** | Vector Search 2.0 | the package `google.cloud.vectorsearch.v1`, `gcloud vector-search`. The earlier **Vector Search**, with index endpoints and node hours, is a separate product and is still on the price page |
| **Rapid Cache** | Anywhere Cache | older storage guides |
| **Rapid Bucket** | Rapid Storage (zonal buckets) | older storage guides |
| **node pool auto-creation** | not a rename: it is the documentation's name for the capability, and node auto-provisioning is still the cluster-level setting that turns it on for a whole cluster | cluster settings and GKE guides. From GKE 1.33.3-gke.1136000 a ComputeClass can turn it on without that setting |
| **vLLM JAX** | the `tpu-inference` plugin for vLLM | the packages `vllm-tpu` and `tpu-inference`. `vllm-torchtpu` is a different plugin, for PyTorch models |
| **GKE Inference Gateway** | unchanged; since llm-d 1.0 (2026-10-20) Google describes it as the llm-d router in Gateway mode | — |

---

## 3. The map, layer by layer

Read the figure and the tables from the top, as a request does: an agent (07) calls through a gateway (06) to a pool
of replicas (05), each an engine (04) that Kubernetes placed (03) on a runtime (02) and a machine (01).

![The eight layers of the repository, from agents (07) at the top to hardware (01) and foundations (00) at the bottom, each with its job and the Google Cloud products that implement it; the products that a lab here uses are marked with a dot](site/assets/google-cloud-map.svg)

*Read the rows from 07 down to 01, with the foundations beneath: each gives a layer's job and its main Google Cloud
products. A teal product with a dot is one that a lab here deploys or calls; an outlined one is only in the primers.*

### 07 · Agents and applications

The layer's job is to run the loop, keep its state and contain its tools. The decision that matters is who operates
the process: Agent Runtime does it for you, while on Cloud Run and GKE you keep control of the container and of its
service account.

| Concept | On Google Cloud | Stage | Learn it here | Run it here |
|---|---|---|---|---|
| Agent loop and workflows | ADK 2: `LlmAgent`, `Workflow` | GA, 2026-05-19 | [platform lab](07-application-agent-framework/agent-fundamentals/gcp-agent-platform-lab/README.md#on-google-cloud) | [`lra-gcp/examples`](07-application-agent-framework/long-running-durable/lra-gcp/examples/), on ADK; T0: [`notebooks`](07-application-agent-framework/agent-fundamentals/gcp-agent-platform-lab/notebooks/) 01–02 |
| Managed host | Agent Runtime with Sessions | GA: as Vertex AI Agent Engine from 2025-03-04, renamed on 2026-04-22. Sessions: GA | [durable §6](07-application-agent-framework/long-running-durable/PRIMER.md#6-three-reference-architectures) | [`adk_agent_engine/`](07-application-agent-framework/long-running-durable/lra-gcp/examples/adk_agent_engine/README.md) |
| Queue of steps, long waits | Cloud Tasks; Cloud Workflows callbacks | GA | [durable §5](07-application-agent-framework/long-running-durable/PRIMER.md#5-gcp-building-blocks--and-the-numbers-that-decide-the-design) | [`lra-gcp` Terraform](07-application-agent-framework/long-running-durable/lra-gcp/infra/terraform/) |
| Checkpoints and leases | Firestore transactions | GA | [durable §3](07-application-agent-framework/long-running-durable/PRIMER.md#3-the-five-invariants) | [`lra-gcp` Terraform](07-application-agent-framework/long-running-durable/lra-gcp/infra/terraform/) |
| Managed long-term memory | Memory Bank | GA | [memory §2](07-application-agent-framework/agent-memory/PRIMER.md#2-the-write-path-extraction-provenance-and-write-policy) | not in a lab |
| Your own memory store | Cloud SQL or AlloyDB with pgvector | GA | [memory §3](07-application-agent-framework/agent-memory/PRIMER.md#3-retrieval-similarity-recency-and-importance) | [`memory-lab/deploy/gcp`](07-application-agent-framework/agent-memory/memory-lab/deploy/gcp/README.md) |
| Vector search as a service | Agent Retrieval; the ScaNN index of AlloyDB; BigQuery | GA; Agent Retrieval from 2026-03-05, then named Vector Search 2.0 | [vector databases §5](07-application-agent-framework/retrieval-rag/vector-databases-primer.md#5-index-families) | T0 only: [`vector_stores`](07-application-agent-framework/retrieval-rag/vector_stores/) |
| Sandbox that you own | GKE Sandbox, type `GVISOR` | GA | [sandbox §2](07-application-agent-framework/sandboxed-execution/PRIMER.md#2-the-isolation-ladder) | [`deploy/gcp`](07-application-agent-framework/sandboxed-execution/sandbox-lab/deploy/gcp/README.md), [`deploy/gke`](07-application-agent-framework/sandboxed-execution/sandbox-lab/deploy/gke/) |
| Warm pool, idle agents | GKE Agent Sandbox; Agent Substrate for idle agents | GA, May 2026 or 2026-11-12 (§8); 1.0 and GA, 2026-11-09 | [sandbox §5](07-application-agent-framework/sandboxed-execution/PRIMER.md#5-sandboxes-on-kubernetes) | [`deploy/gke/optional`](07-application-agent-framework/sandboxed-execution/sandbox-lab/deploy/gke/optional/), open source controller |
| Sandbox with no node pool | Agent Sandbox of the Gemini platform; Cloud Run sandboxes | GA; public Preview, 2026-07-08 | [sandbox §9](07-application-agent-framework/sandboxed-execution/PRIMER.md#9-where-to-run-it) | not in a lab |

### 06 · Gateway

The layer's job is to decide who may call what, and how many tokens each caller may spend. The decision that matters
is where a limit is enforced: the managed token limits count the output after the response, so a limit that must hold
during long streams needs your own gateway.

| Concept | On Google Cloud | Stage | Learn it here | Run it here |
|---|---|---|---|---|
| One front door | your gateway on Cloud Run or GKE; Agent Gateway for agent traffic | Agent Gateway: GA, 2026-06-18; on GKE, Preview, 2026-11-12 | [gateway §1](06-gateway/llm-gateway/PRIMER.md#1-one-front-door-one-api) | [`gateway-lab/deploy/gcp`](06-gateway/llm-gateway/gateway-lab/deploy/gcp/README.md), your own gateway; [identity Terraform](06-gateway/identity-security/agentic-identity-gcp-lab/infra/terraform/README.md), Agent Gateway, off by default |
| Token limits | Apigee `LLMTokenQuota`; token budgets in Agent Gateway | GA, 2025-12-23; Preview, 2026-12-08 | [gateway §4](06-gateway/llm-gateway/PRIMER.md#4-streaming-aware-rate-limits) | T0 only: [`gateway-core`](06-gateway/llm-gateway/gateway-core/notebooks/) 04 |
| Service classes | Priority at 1.8× the Standard price; Batch and Deferred at 0.5× | Deferred: GA, 2026-11-16 | [scaling §5.1](06-gateway/scaling-admission-cost/agentic-scaling-lab/docs/01-scaling-primer.md#51-quota-strategy-and-client-side-smoothing) | not in a lab |
| Reserved model capacity | Provisioned Throughput, in GSUs | available | [scaling §3.5](06-gateway/scaling-admission-cost/agentic-scaling-lab/docs/01-scaling-primer.md#35-provisioned-throughput) | T0 only: [`notebooks`](06-gateway/scaling-admission-cost/agentic-scaling-lab/notebooks/) 01 |
| Limit on the bill | spend caps on budgets, for four services | GA, 2026-10-13 | [scaling §5.11](06-gateway/scaling-admission-cost/agentic-scaling-lab/docs/01-scaling-primer.md#511-multi-agent-designs-and-budgets) | not in a lab |
| Guardrails | Model Armor; Semantic Governance Policy | GA, 2026-06-24 on Agent Gateway; GA, 2026-12-11 | [gateway §7](06-gateway/llm-gateway/PRIMER.md#7-guardrails-and-what-they-cost) | [identity Terraform](06-gateway/identity-security/agentic-identity-gcp-lab/infra/terraform/README.md), Model Armor |
| An identity per agent | Agent Identity on Agent Runtime, Cloud Run, Compute Engine, GKE | Agent Runtime: GA, 2026-04-22. GKE: GA, 2026-12-16. Cloud Run and Compute Engine: Preview | [identity §3.3](06-gateway/identity-security/agentic-identity-gcp-lab/docs/primer.md#33-what-agent-identity-should-mean-and-how-gcp-implements-it) | [identity Terraform](06-gateway/identity-security/agentic-identity-gcp-lab/infra/terraform/README.md) |
| Acting for a user | Auth Manager; actor tokens in Workload Identity Federation | GA, 2026-08-22; Preview | [identity §3.5](06-gateway/identity-security/agentic-identity-gcp-lab/docs/primer.md#35-delegation-mechanics-standards-you-should-be-able-to-draw) | [identity Terraform](06-gateway/identity-security/agentic-identity-gcp-lab/infra/terraform/README.md), Auth Manager |
| Tools over MCP | Agent Registry; MCP servers that Google operates | registry skills: GA, 2026-11-06. Cloud Run, AlloyDB, Firestore servers: GA, April 2026 | [gateway §8](06-gateway/llm-gateway/PRIMER.md#8-the-gateway-as-an-mcp-client) | [identity Terraform](06-gateway/identity-security/agentic-identity-gcp-lab/infra/terraform/README.md), registry entry |

### 05 · Orchestrator

The layer's job is to run many replicas as one service. Google Cloud operates the Gateway, the load balancer and the
InferencePool CRD; you install the endpoint picker and choose its scorers, the scaling signal and whether to split
prefill from decode.

| Concept | On Google Cloud | Stage | Learn it here | Run it here |
|---|---|---|---|---|
| Cache-aware routing | GKE Inference Gateway with the llm-d endpoint picker | GA | [orchestration §2.4](05-orchestrator/serving-orchestration/PRIMER.md#24-the-endpoint-picker-filters--scorers--picker) | [`deploy/gke`](05-orchestrator/serving-orchestration/inference-gateway-lab/deploy/gke/README.md) |
| Routing on predicted latency | an option of the same gateway | Preview; announced 2026-04-22 | [orchestration §2.4](05-orchestrator/serving-orchestration/PRIMER.md#24-the-endpoint-picker-filters--scorers--picker) | not in a lab |
| Flow control, priorities | the `flowControl` gate and `InferenceObjective` of the picker | llm-d 1.1, gate off by default | [orchestration §3](05-orchestrator/serving-orchestration/PRIMER.md#3-flow-control-and-priorities) | priorities in [`deploy/gke`](05-orchestrator/serving-orchestration/inference-gateway-lab/deploy/gke/README.md) |
| Autoscaling signal | HPA on Managed Service for Prometheus: an adapter that you install, or `AutoscalingMetric` with GKE's managed adapter | `AutoscalingMetric`: Preview; announced 2026-09-23 | [orchestration §4.2](05-orchestrator/serving-orchestration/PRIMER.md#42-which-signal) | the adapter, in [`deploy/gke`](05-orchestrator/serving-orchestration/inference-gateway-lab/deploy/gke/README.md) |
| Scale to zero | HPA with `minReplicas: 0` from GKE 1.37 | beta in Kubernetes 1.37 | [orchestration §4.4](05-orchestrator/serving-orchestration/PRIMER.md#44-scale-to-zero-and-keda) | the node pool only, in [`deploy/gke`](05-orchestrator/serving-orchestration/inference-gateway-lab/deploy/gke/README.md) |
| Size before you deploy | GKE Inference Quickstart | GA | [orchestration §4.5](05-orchestrator/serving-orchestration/PRIMER.md#45-sla-planners) | not in a lab |
| Prefill/decode split | two pools behind GKE Inference Gateway, on RDMA nodes | GA by Google's posts, April 2026 | [orchestration §5](05-orchestrator/serving-orchestration/PRIMER.md#5-prefilldecode-disaggregation) | T0 only: [`orchestrator-core`](05-orchestrator/serving-orchestration/orchestrator-core/notebooks/) 04 |
| KV cache beyond HBM | tiers on host RAM, Local SSD, Managed Lustre, Cloud Storage | no stage found | [orchestration §6](05-orchestrator/serving-orchestration/PRIMER.md#6-kv-cache-beyond-hbm) | T0 only: [`orchestrator-core`](05-orchestrator/serving-orchestration/orchestrator-core/notebooks/) 05 |
| Many clusters | multi-cluster GKE Inference Gateway | Preview, 2026-03-17 | [orchestration map](05-orchestrator/serving-orchestration/PRIMER.md#on-google-cloud) | not in a lab |

### 04 · Inference engine

The layer's job is to run one model fast. The engine and its flags do not change on Google Cloud; the decision is who
operates it, and the GPU generation then decides which kernels and number formats you get.

| Concept | On Google Cloud | Stage | Learn it here | Run it here |
|---|---|---|---|---|
| One endpoint, scale to zero | Cloud Run with an L4 or an RTX PRO 6000 | GA | [engine §12](04-inference-engine/serving-engine/PRIMER.md#12-engines-and-where-to-run-them) | [`cloud-run/terraform`](04-inference-engine/serving-engine/vllm-serving-lab/deploy/gcp/cloud-run/terraform/), L4 |
| Engine in a cluster | GKE with a GPU node pool | GA | [engine §12](04-inference-engine/serving-engine/PRIMER.md#12-engines-and-where-to-run-them) | [`deploy/gcp/gke`](04-inference-engine/serving-engine/vllm-serving-lab/deploy/gcp/gke/), L4 Spot |
| Managed endpoint | Model Garden with Google's vLLM container | GA; its scale to zero is Preview | [engine map](04-inference-engine/serving-engine/PRIMER.md#on-google-cloud) | not in a lab |
| FP8 weights and KV | G2 and Cloud Run (L4); A3 (H100, H200) | GA | [quantization §5](04-inference-engine/quantization/PRIMER.md#5-weight-and-activation-quantization) | [`quant-lab/deploy/gcp`](04-inference-engine/quantization/quant-lab/deploy/gcp/README.md) |
| FP4 weights | G4 and Cloud Run (RTX PRO 6000); A4 (B200); A4X | GA | [quantization §2](04-inference-engine/quantization/PRIMER.md#mxfp4-and-nvfp4) | T0 only: [`quant-lab`](04-inference-engine/quantization/quant-lab/notebooks/) 05 |
| Attention kernel | set by the machine family. In vLLM 0.36.0: FA2 on G2 and G4; FA3 on A3, or FA4 there with an FP8 KV cache; FlashInfer on A4 | GA | [FlashAttention §7.4](04-inference-engine/flash-attention/flash-attention-deep-dive.md#74-how-vllm-picks-a-backend-and-builds-attention-metadata) | T0 only |
| Knobs for a latency target | GKE Inference Quickstart: measured profiles and a manifest | GA | [engine §11](04-inference-engine/serving-engine/PRIMER.md#11-measuring-an-engine) | not in a lab |
| Engine metrics | Managed Service for Prometheus | GA | [engine §11](04-inference-engine/serving-engine/PRIMER.md#11-measuring-an-engine) | [`podmonitoring.yaml`](04-inference-engine/serving-engine/vllm-serving-lab/deploy/gcp/gke/podmonitoring.yaml) |
| Serving on a TPU | `vllm-torchtpu` for PyTorch models; vLLM JAX | open source, 2026-10-19 | [engine map](04-inference-engine/serving-engine/PRIMER.md#on-google-cloud) | not in a lab |

### 03 · Kubernetes and GPU scheduling

The layer's job is to make GPUs schedulable and to obtain them. GKE operates the control plane, the driver and the
device plugin; the capacity type is the first decision, because it decides whether a gang starts at once, later or on
a fixed date.

| Concept | On Google Cloud | Stage | Learn it here | Run it here |
|---|---|---|---|---|
| Device plugin and drivers | operated by GKE | GA | [scheduling §2](03-kubernetes-gpu/gpu-scheduling/PRIMER.md#2-gpu-operator-vs-managed-drivers) | [`deploy/gcp`](03-kubernetes-gpu/gpu-scheduling/k8s-gpu-lab/deploy/gcp/README.md) |
| DRA | managed DRANET for the NICs; NVIDIA's DRA driver for GPUs, which you install | DRANET: GA, 2026-04-08 | [scheduling §1.5](03-kubernetes-gpu/gpu-scheduling/PRIMER.md#15-dynamic-resource-allocation-dra) | not in a lab |
| Gangs, queues, quota | open-source Kueue, JobSet and LWS on GKE | upstream releases | [scheduling §6](03-kubernetes-gpu/gpu-scheduling/PRIMER.md#6-queues-quotas-and-multi-tenancy-with-kueue) | [`deploy/gke`](03-kubernetes-gpu/gpu-scheduling/k8s-gpu-lab/deploy/gke/README.md) |
| Topology | compact placement, `gce-topology-*` labels, Kueue TAS; dynamic slicing for TPUs | slicing: GA, 2026-08-03 | [scheduling §5](03-kubernetes-gpu/gpu-scheduling/PRIMER.md#5-topology-aware-placement) | T0 + Docker: [`deploy/kind`](03-kubernetes-gpu/gpu-scheduling/k8s-gpu-lab/deploy/kind/README.md) |
| Node autoscaling | cluster autoscaler, from zero nodes | GA; scale to zero of a whole cluster needs GKE 1.37.1-gke.3020000 | [scheduling §7.1](03-kubernetes-gpu/gpu-scheduling/PRIMER.md#71-the-cluster-autoscaler-for-gpu-pools) | [`deploy/gcp`](03-kubernetes-gpu/gpu-scheduling/k8s-gpu-lab/deploy/gcp/README.md) |
| Capacity for a gang | DWS flex-start with queued provisioning; calendar mode | GA; calendar mode from 2025-12-17 | [scheduling §7.2](03-kubernetes-gpu/gpu-scheduling/PRIMER.md#72-obtainability) | [`deploy/gke`](03-kubernetes-gpu/gpu-scheduling/k8s-gpu-lab/deploy/gke/README.md), flex-start |
| Fallback list | custom ComputeClass; `CapacityQuota` | GA; Preview, December 2026 | [scheduling §7.3](03-kubernetes-gpu/gpu-scheduling/PRIMER.md#73-queued-provisioning-computeclass-autopilot) | [`30-computeclass-l4.yaml`](03-kubernetes-gpu/gpu-scheduling/k8s-gpu-lab/deploy/gke/30-computeclass-l4.yaml) |
| Warm nodes | capacity buffers; for GPU nodes, a `CapacityBuffer` that you define | GA, 2026-11-11 | [scheduling §8](03-kubernetes-gpu/gpu-scheduling/PRIMER.md#8-startup-latency) | not in a lab |
| Fast start | image streaming, Cloud Storage FUSE, Pod snapshots | GA; Pod snapshots: GA, 2026-05-06, not with the FUSE sidecar | [scheduling §8](03-kubernetes-gpu/gpu-scheduling/PRIMER.md#8-startup-latency) | streaming and FUSE, in [`deploy/gke`](03-kubernetes-gpu/gpu-scheduling/k8s-gpu-lab/deploy/gke/README.md) |
| Shared GPUs | time-sharing, MPS and MIG per node pool | GA | [scheduling §9](03-kubernetes-gpu/gpu-scheduling/PRIMER.md#9-sharing-gpus-at-the-cluster-level) | [`50-time-sharing-l4.yaml`](03-kubernetes-gpu/gpu-scheduling/k8s-gpu-lab/deploy/gke/50-time-sharing-l4.yaml) |

### 02 · CUDA, NCCL and runtime

On Google Cloud this layer is mostly settings of a GKE node pool: the driver, the sharing mode and the DCGM metrics.
Your image still brings the CUDA userland, so the driver compatibility rules are yours to check.

| Concept | On Google Cloud | Stage | Learn it here | Run it here |
|---|---|---|---|---|
| Driver | installed by GKE, chosen per node pool | GA | [runtime §1.2](02-cuda-nccl-runtime/cuda-and-nccl/PRIMER.md#12-gate-1-driver-and-runtime) | [`deploy/gcp`](02-cuda-nccl-runtime/cuda-and-nccl/cuda-nccl-lab/deploy/gcp/README.md) |
| How a container gets a GPU | GKE's own device plugin | GA, as in layer 03 | [runtime §6](02-cuda-nccl-runtime/cuda-and-nccl/PRIMER.md#6-how-a-container-gets-a-gpu) | [`deploy/gke`](02-cuda-nccl-runtime/cuda-and-nccl/cuda-nccl-lab/deploy/gke/README.md) |
| NCCL network plugin | gIB on RDMA machines; GPUDirect-TCPXO on A3 Mega; GPUDirect-TCPX on A3 High | stage not read | [runtime §5.7](02-cuda-nccl-runtime/cuda-and-nccl/PRIMER.md#57-nccl-in-practice) | not in a lab |
| RDMA NICs for a pod | managed DRANET | GA, 2026-04-08 | [runtime §5.7](02-cuda-nccl-runtime/cuda-and-nccl/PRIMER.md#57-nccl-in-practice) | not in a lab |
| MIG | `gpu_partition_size` of the node pool | GA | [runtime §7.2](02-cuda-nccl-runtime/cuda-and-nccl/PRIMER.md#72-mig-partitions) | [`deploy/gke`](02-cuda-nccl-runtime/cuda-and-nccl/cuda-nccl-lab/deploy/gke/README.md), pool off by default |
| MPS, time-slicing | `gpu_sharing_config` of the node pool | GA | [runtime §7.4](02-cuda-nccl-runtime/cuda-and-nccl/PRIMER.md#74-time-slicing-turns) | [`deploy/gke`](02-cuda-nccl-runtime/cuda-and-nccl/cuda-nccl-lab/deploy/gke/README.md), pool off by default |
| DCGM metrics | GKE's managed collection, in Managed Service for Prometheus | stage not read | [runtime §8.2](02-cuda-nccl-runtime/cuda-and-nccl/PRIMER.md#82-dcgm-and-why-gpu-util-misleads) | [`deploy/gcp`](02-cuda-nccl-runtime/cuda-and-nccl/cuda-nccl-lab/deploy/gcp/README.md); T0: [`notebooks`](02-cuda-nccl-runtime/cuda-and-nccl/cuda-nccl-lab/notebooks/) 06 |
| Traces without a collector | Managed OpenTelemetry for GKE | GA, 2026-10-29 | [runtime §8.5](02-cuda-nccl-runtime/cuda-and-nccl/PRIMER.md#85-fleet-practice) | not in a lab |
| Triage of a faulty GPU | GPU Health Recovery, for A4X and A4X Max | Preview, December 2026 | [runtime §8.4](02-cuda-nccl-runtime/cuda-and-nccl/PRIMER.md#84-xids-ecc-and-row-remapping) | not in a lab |

### 01 · Hardware and fabric

The layer's job is to supply FLOPs, bytes per second and a domain in which GPUs talk fast. You do not build any of it:
the machine family fixes the accelerator, the NVLink domain and the NICs together, so the choice of family is the
hardware design.

| Concept | On Google Cloud | Stage | Learn it here | Run it here |
|---|---|---|---|---|
| A small replica | G2 (L4), A2 (A100), G4 (RTX PRO 6000) | GA | [roofline §3](01-hardware-gpu-fabric/roofline-and-fabric/PRIMER.md#3-llm-inference-on-the-roofline) | [`deploy/gcp`](01-hardware-gpu-fabric/roofline-and-fabric/gpu-bench-lab/deploy/gcp/README.md), L4 |
| An NVLink domain of up to 8 GPUs | A2, A3 (H100), A3 Ultra (H200), A4 (B200) | GA | [roofline §5.1](01-hardware-gpu-fabric/roofline-and-fabric/PRIMER.md#51-the-link-ladder) | [`deploy/gcp`](01-hardware-gpu-fabric/roofline-and-fabric/gpu-bench-lab/deploy/gcp/README.md), `a2-highgpu-2g` |
| An NVLink domain of 72 GPUs | A4X, A4X Max, A5X | GA; A5X from 2026-11-06 | [deployment §6](01-hardware-gpu-fabric/gpu-deployment/gpu-deployment-primer.md#6-the-rack-is-the-new-unit-of-deployment) | not in a lab |
| A torus domain | TPU v5e, Trillium, Ironwood; TPU 8t and 8i | GA; 8t and 8i announced, "coming soon" | [roofline §9](01-hardware-gpu-fabric/roofline-and-fabric/PRIMER.md#9-the-accelerator-landscape-september-2026-snapshot) | not in a lab |
| Scale-out fabric | GPUDirect-TCPX, TCPXO or RDMA, by family; Virgo Network on A5X | GA | [roofline §5.4](01-hardware-gpu-fabric/roofline-and-fabric/PRIMER.md#54-topology-rails-fat-trees-oversubscription-bisection) | not in a lab |
| Weights in parallel | Cloud Storage with FUSE or the Run:ai Model Streamer; Rapid Cache; Hyperdisk ML | GA | [roofline §6](01-hardware-gpu-fabric/roofline-and-fabric/PRIMER.md#6-storage-and-cold-start) | FUSE, in [layer 03's `deploy/gke`](03-kubernetes-gpu/gpu-scheduling/k8s-gpu-lab/deploy/gke/README.md) |
| Checkpoint storage | Managed Lustre | GA | [roofline §7.2](01-hardware-gpu-fabric/roofline-and-fabric/PRIMER.md#72-how-often-to-checkpoint-youngdaly) | not in a lab |
| Failures and repair | Cluster Director, for Slurm clusters | GA, 2025-12-18 | [roofline §7](01-hardware-gpu-fabric/roofline-and-fabric/PRIMER.md#7-reliability-at-scale) | not in a lab |
| Price and obtainability | on demand, Spot, DWS, reservations; `gcloud compute advice capacity` | GA; advice: Preview (the command is GA in gcloud) | [roofline §10.1](01-hardware-gpu-fabric/roofline-and-fabric/PRIMER.md#101-on-google-cloud) | Spot, in [`deploy/gcp`](01-hardware-gpu-fabric/roofline-and-fabric/gpu-bench-lab/deploy/gcp/README.md) |

### 00 · Foundations

The layer's job here is to turn a model into a purchase: tokens from a managed model, or GPU-hours for your own
weights. The decision needs two numbers that the primers compute, the tokens per second you can keep busy and the
memory that the model needs.

| Concept | On Google Cloud | Stage | Learn it here | Run it here |
|---|---|---|---|---|
| Closed frontier model | Gemini 4: Neon, Hydrogen, Carbon, Argon; Gemini Helium | GA, 2026-10-13 to 2026-11-18; Helium: GA, 2026-12-18, for verified enterprise customers in select regions | [landscape §6](00-foundations/model-landscape/open-weight-llms-primer.md#6-where-the-frontier-is-now) | not in a lab; layer 07 uses a Flash model |
| Hosted open model | managed open models in Model Garden, priced per token | available | [landscape map](00-foundations/model-landscape/open-weight-llms-primer.md#on-google-cloud) | not in a lab |
| Your own replicas | GPU-hours on GKE or Cloud Run | GA | [capacity planning](00-foundations/gpu-capacity-planning/PRIMER.md#on-google-cloud) | T0 only: [`capacity.py`](00-foundations/gpu-capacity-planning/capacity.py) |
| A large MoE model | A3 Ultra or A4 for one node; A4X to A5X for wide-EP | GA | [MoE §6.5](00-foundations/mixture-of-experts/PRIMER.md#65-data-parallel-attention--ep-wide-ep) | two L4s only: [`moe-lab/deploy/gke`](00-foundations/mixture-of-experts/moe-lab/deploy/gke/README.md) |
| Thinking model on your engine | vLLM on Cloud Run or GKE | GA | [RL §7](00-foundations/rl-and-thinking-models/PRIMER.md#7-what-thinking-does-to-serving) | [`thinking-lab/deploy/gcp`](00-foundations/rl-and-thinking-models/thinking-lab/deploy/gcp/README.md) |
| Supervised tuning | managed tuning of Gemini and of some open models | 3.8 Flash: GA, 2026-11-20 | [distillation §3](00-foundations/distillation/PRIMER.md#3-sequence-level-distillation-learning-from-the-teachers-outputs) | not in a lab |
| RL tuning | RL tuning of some Gemini Flash models; your own loop on GKE | Preview, 2026-06-15; recipes | [RL §4](00-foundations/rl-and-thinking-models/PRIMER.md#4-rl-with-verifiable-rewards-and-grpo) | not in a lab |
| Teacher data | Batch or Deferred at half price; your own teacher on Cloud Run | Deferred: GA, 2026-11-16 | [distillation §3](00-foundations/distillation/PRIMER.md#3-sequence-level-distillation-learning-from-the-teachers-outputs) | [`distill-lab/deploy/gcp`](00-foundations/distillation/distill-lab/deploy/gcp/README.md), own teacher |

---

## 4. What Google Cloud added in 2026

Newest first. The last column links the primer section where the addition changes a decision. Where the documentation's
release notes date a launch, the row has that date. A month without a day means that the source gives no day. An entry
marked "post" has the date of Google's announcement, because no release note dates it, and an entry marked "gcloud" has
the date of the tool's release, not of a launch. An open-source release has the date of its tag or its package. A blog
page prints its date in the time zone of the server that answers, so the same post can show two days, one day apart.

| Date | Capability | Stage | Layer | Where it changes a design in this repository |
|---|---|---|---|---|
| 2026-12-18 | Gemini Helium (`gemini-helium`), the fifth of the latest models | GA, for verified enterprise customers in select regions | 00 | [landscape §6](00-foundations/model-landscape/open-weight-llms-primer.md#6-where-the-frontier-is-now): new prices and cache rules in a routing policy |
| 2026-12-16 | Agent Identity for pods on GKE | GA | 06 | [identity §3.3](06-gateway/identity-security/agentic-identity-gcp-lab/docs/primer.md#33-what-agent-identity-should-mean-and-how-gcp-implements-it): one principal per agent on a runtime that you operate |
| 2026-12-14 | vLLM JAX 0.35.0 (`vllm-tpu`) | open source | 04 | [vLLM internals §4.2](04-inference-engine/vllm-internals/vllm-internals-primer.md#42-blocks-and-the-free-queue): the block size differs on a TPU |
| 2026-12-11 | Semantic Governance Policy | GA | 06 | [identity §10](06-gateway/identity-security/agentic-identity-gcp-lab/docs/primer.md#10-gcp-mapping-and-the-reference-architecture): a check of intent beside deterministic rules |
| 2026-12-10 (post) | A tuned Gemini 3.8 Flash costs the same per token as its base model | available | 00 | [distillation §9](00-foundations/distillation/PRIMER.md#9-the-economics-of-a-student): no idle GPU for a student at low volume |
| 2026-12-08 | Token budgets in Agent Gateway (token management policies) | Preview | 06 | [gateway §4](06-gateway/llm-gateway/PRIMER.md#4-streaming-aware-rate-limits): the count follows the response, so concurrent requests can pass a budget |
| 2026-12-07 | Broad platform roles lose access to memories and sessions | in effect | 07 | [memory §8](07-application-agent-framework/agent-memory/PRIMER.md#8-tenancy-trust-and-memory-poisoning): an agent with its own service account needs `memoryUser` or `sessionUser`; one with Agent Identity does not change |
| 2026-12-03 | Apigee declares a proxy as an LLM proxy and reports its token use; the quota is the older `LLMTokenQuota` policy | GA for Apigee X | 06 | [gateway §4.2](06-gateway/llm-gateway/PRIMER.md#42-reserve--stream--reconcile): the count follows the response, so a burst can overshoot |
| 2026-12-03 (post) | AlloyDB's ScaNN index compresses vectors itself (PCA, then SQ8) | announced | 07 | [vector databases §5](07-application-agent-framework/retrieval-rag/vector-databases-primer.md#5-index-families): the index needs less memory than HNSW |
| 2026-12 | `CapacityQuota` limits the nodes or GPUs of a ComputeClass | Preview | 03 | [scheduling map](03-kubernetes-gpu/gpu-scheduling/PRIMER.md#on-google-cloud): a ceiling per class, beside Kueue's quota |
| 2026-12 | GPU Health Recovery for A4X and A4X Max | Preview | 02 | [runtime §8.4](02-cuda-nccl-runtime/cuda-and-nccl/PRIMER.md#84-xids-ecc-and-row-remapping): a tool finds the fault, a person acts |
| 2026-12 | Agent Anomaly Detection | GA announced (post of 2026-12-10); its page still shows a Preview for approved users | 06 | [identity §10](06-gateway/identity-security/agentic-identity-gcp-lab/docs/primer.md#10-gcp-mapping-and-the-reference-architecture): plan with the Preview until the page says GA |
| 2026-11-24 (post) | Remote MCP servers for Google Workspace | GA | 06 | [identity §7.1](06-gateway/identity-security/agentic-identity-gcp-lab/docs/primer.md#71-mcp-the-server-is-an-oauth-21-resource-server): an agent needs its own OAuth client |
| 2026-11-18 | Half of an RTX PRO 6000 (48 GB) on Cloud Run services, jobs and worker pools | Preview | 02, 04 | [engine §4](04-inference-engine/serving-engine/PRIMER.md#sizing-the-pool-at-start-up): a KV pool between an L4 and a whole GPU |
| 2026-11-17 (gcloud) | A whole GKE Standard cluster scales to zero nodes, from GKE 1.37.1-gke.3020000 | flag in gcloud | 03 | [scheduling §7.1](03-kubernetes-gpu/gpu-scheduling/PRIMER.md#71-the-cluster-autoscaler-for-gpu-pools): the system pool stops billing when idle |
| 2026-11-16 | Deferred tier: agent loops at half the Standard price | GA | 00, 06, 07 | [scaling §5.1](06-gateway/scaling-admission-cost/agentic-scaling-lab/docs/01-scaling-primer.md#51-quota-strategy-and-client-side-smoothing): background turns leave the peak |
| 2026-11-12 | Agent Gateway for agents on GKE (Rapid channel, two regions; announced 2026-11-30) | Preview | 06 | [gateway §1.2](06-gateway/llm-gateway/PRIMER.md#12-the-split-gateway-router-engine): enforcement outside the pod |
| 2026-11-11 | Capacity buffers | GA | 03, 05 | [scheduling §8](03-kubernetes-gpu/gpu-scheduling/PRIMER.md#8-startup-latency): declared spare nodes in place of balloon pods |
| 2026-11-09 | TPU Sync moves KV between TPUs and hosts | open source | 05 | [orchestration §5.5](05-orchestrator/serving-orchestration/PRIMER.md#55-the-implementations): the TPU form of NIXL |
| 2026-11-09 | Agent Substrate 1.0 on GKE | GA | 07 | [sandbox §5](07-application-agent-framework/sandboxed-execution/PRIMER.md#the-shape-a-job-per-call-or-a-warm-pool): an idle agent becomes a snapshot |
| 2026-11-09 | Pathways on Cloud on GKE: elastic training, and suspend and resume of a job | GA | 01 | [roofline §7.2](01-hardware-gpu-fabric/roofline-and-fabric/PRIMER.md#72-how-often-to-checkpoint-youngdaly): a job continues on the healthy slices when one fails |
| 2026-11-06 (post) | A5X, Vera Rubin NVL72 | GA, by allowlist and reservation | 01, 02 | [roofline §9](01-hardware-gpu-fabric/roofline-and-fabric/PRIMER.md#9-the-accelerator-landscape-september-2026-snapshot): 72 Rubin GPUs in one NVLink domain |
| 2026-11-06 | Standalone skills in Agent Registry | GA | 06 | [identity §10](06-gateway/identity-security/agentic-identity-gcp-lab/docs/primer.md#10-gcp-mapping-and-the-reference-architecture): a skill has an owner and a version, like a tool |
| 2026-11-04 | ADK 2.14: resume and the A2A integration lose their experimental mark | stable | 07 | [durable §6 C](07-application-agent-framework/long-running-durable/PRIMER.md#c-adk-2-on-cloud-run-with-cloud-sql-sessions-this-repos-lra-gcpexamplesadk_ticket_queue): still at-least-once, so tools stay idempotent |
| 2026-11-02 | Unified Access Policies: allow and deny in one policy | Preview | 06 | [identity §4.5](06-gateway/identity-security/agentic-identity-gcp-lab/docs/primer.md#45-bounding-the-envelope-deny-pab-and-org-policy): one envelope per agent principal |
| 2026-10-30 | Cloud Run GPU jobs of up to 12 hours (1 hour before) | Preview | 00, 04, 07 | [engine map](04-inference-engine/serving-engine/PRIMER.md#on-google-cloud): offline batches with no cluster |
| 2026-10-29 | Managed OpenTelemetry for GKE, from GKE 1.37.1-gke.1697000 (Preview from 2026-03-10; the gcloud flag is of 2026-07-14) | GA | 02 | [runtime map](02-cuda-nccl-runtime/cuda-and-nccl/PRIMER.md#on-google-cloud): an OTLP path with no collector to operate |
| 2026-10-28 | Four-level ScaNN index in AlloyDB, on PostgreSQL 17 and later (Preview from 2026-04-16; Google's post is of 2026-08-20) | GA | 07 | [vector databases §5](07-application-agent-framework/retrieval-rag/vector-databases-primer.md#5-index-families): the search cost grows more slowly with the collection |
| 2026-10-27 (gcloud) | Actor tokens in Workload Identity Federation | Preview | 06 | [identity §3.5](06-gateway/identity-security/agentic-identity-gcp-lab/docs/primer.md#35-delegation-mechanics-standards-you-should-be-able-to-draw): Google's STS can show who acts for whom |
| 2026-10-22 (post) | Agent Compute Engine: one microVM per agent | announced, no Preview yet | 07 | [sandbox map](07-application-agent-framework/sandboxed-execution/PRIMER.md#on-google-cloud): a direction, not a component |
| 2026-10-21 (post) | OpenAI models in Model Garden | private preview; limited GA by 2026-12-23 | 00, 06 | [gateway §2.1](06-gateway/llm-gateway/PRIMER.md#21-aliases-and-chains): another target in a chain, through an adapter |
| 2026-10-20 | llm-d 1.0; GKE Inference Gateway described as its router | 1.0 | 05 | [orchestration §9](05-orchestrator/serving-orchestration/PRIMER.md#9-the-kubernetes-native-stack-september-2026): one router to learn, on any cluster |
| 2026-10-19 | `vllm-torchtpu` runs vLLM's PyTorch models on a TPU | open source | 04 | [engine §12](04-inference-engine/serving-engine/PRIMER.md#12-engines-and-where-to-run-them): a TPU without a JAX port of the model |
| 2026-10-13 | Spend caps on budgets (announced 2026-10-30) | GA | 06 | [scaling guide §5.8](06-gateway/scaling-admission-cost/agentic-scaling-lab/docs/scaling-agentic-solutions-on-google-cloud.md#58-budgets-multi-agent-topologies-and-tenancy): the last limit, after the budget of the turn |
| 2026-10-13 | Gemini 4, first model (Argon); then Carbon 2026-11-10, Hydrogen 2026-11-12, Neon 2026-11-18 | GA | 00 | [landscape §6](00-foundations/model-landscape/open-weight-llms-primer.md#6-where-the-frontier-is-now): new prices and cache rules in a routing policy |
| 2026-10-07 | GKE Sandbox type `MICROVM` | GA, from GKE 1.37.0-gke.4713000 | 07 | [sandbox §2](07-application-agent-framework/sandboxed-execution/PRIMER.md#container-gvisor-and-vm-rungs): a guest kernel per pod |
| 2026-09-30 | Retry settings on one Cloud Tasks task (Preview from 2026-07-21; the gcloud flags are of 2026-11-17) | GA | 07 | [durable P1](07-application-agent-framework/long-running-durable/PRIMER.md#p1--durable-agent-loop-coreenginepy-examplestool_agentpy-notebooks-01-and-05-lra-core-notebook-01): one queue, different retry budgets |
| 2026-09-23 (post) | `AutoscalingMetric`: PromQL to the HPA with no third-party adapter | Preview | 05 | [orchestration §4.4](05-orchestrator/serving-orchestration/PRIMER.md#44-scale-to-zero-and-keda): with GKE 1.37, zero replicas without KEDA |
| 2026-09 (post) | RL SDK of GKE Agent Sandbox | GA by the post; the SDK's own changelog says `0.1.0.dev0` | 00, 07 | [RL §8](00-foundations/rl-and-thinking-models/PRIMER.md#8-the-rl-training-stack-in-brief): environments from a warm pool |
| 2026-08-03 | GKE dynamic slicing for Ironwood TPUs (Google's digest lists it under November) | GA | 01, 03 | [roofline §7.2](01-hardware-gpu-fabric/roofline-and-fabric/PRIMER.md#72-how-often-to-checkpoint-youngdaly): a shorter recovery changes the checkpoint interval |
| 2026-07-08 | Cloud Run sandboxes | public Preview | 07 | [sandbox §9](07-application-agent-framework/sandboxed-execution/PRIMER.md#9-where-to-run-it): closed egress by default, no node pool |
| 2026-06-18 | Agent Gateway | GA | 06 | [gateway §1.2](06-gateway/llm-gateway/PRIMER.md#12-the-split-gateway-router-engine): identity and policy for LLM, MCP and A2A traffic |
| 2026-06-15 | `gcloud compute advice capacity` for Spot VMs; flex-start from 2026-12-18 | Preview (the command is GA in gcloud from 2026-10-13) | 01, 03 | [capacity planning](00-foundations/gpu-capacity-planning/PRIMER.md#decisions-worth-defending): ask before you commit to a shape |
| 2026-05-06 | Pod snapshots: CPU and GPU memory restored in place of a cold start | GA; the gcloud flags are of 2026-04-28 | 03, 05, 07 | [scheduling §8](03-kubernetes-gpu/gpu-scheduling/PRIMER.md#8-startup-latency): only on gVisor, and one GPU per pod except on L4 |
| 2026-05 | GKE Agent Sandbox | GA by Google's digest and the add-on's gcloud flag; the release notes give GA on 2026-11-12, with the open source install (§8) | 07 | [sandbox map](07-application-agent-framework/sandboxed-execution/PRIMER.md#on-google-cloud): a warm pool behind a claim |
| 2026-04-22 (post) | TPU 8t for training, TPU 8i for serving | announced, "coming soon" | 01 | [roofline §9](01-hardware-gpu-fabric/roofline-and-fabric/PRIMER.md#9-the-accelerator-landscape-september-2026-snapshot): one ridge per job |
| 2026-04 | Managed DRANET (2026-04-08); prefill/decode split behind GKE Inference Gateway (by Google's posts) | GA | 02, 03, 05 | [scheduling §1.5](03-kubernetes-gpu/gpu-scheduling/PRIMER.md#15-dynamic-resource-allocation-dra): a pod claims its NICs beside its GPUs |
| 2026-03-10 | Rapid Bucket; Anywhere Cache becomes Rapid Cache on 2026-03-24 | GA | 01 | [roofline §6.1](01-hardware-gpu-fabric/roofline-and-fabric/PRIMER.md#61-parallel-and-streamed-loading): the limit moves from the bucket to the reader |
| 2026-03-05 | Agent Retrieval (then Vector Search 2.0) | GA | 07 | [vector databases §10](07-application-agent-framework/retrieval-rag/vector-databases-primer.md#10-hybrid-search-multi-vector-and-reranking): embedding, hybrid search and fusion in one request |

**Managed pieces that can replace something you built.** At GA:

- the Deferred tier, for a home-made queue of background model calls;
- spend caps, for a script that disables billing, but only for the four services that a cap covers: the Gemini API,
  the Gemini platform, Cloud Run and Cloud Run functions. A cap does not cover Compute Engine or GKE, so keep another
  guard for GPU VMs and GKE nodes;
- Managed OpenTelemetry, for a collector;
- capacity buffers, for balloon pods. For GPU nodes you define the buffer yourself, as a `CapacityBuffer` whose pod
  template requests GPUs. A standby buffer and a buffer in a ComputeClass hold no GPUs or TPUs;
- Agent Retrieval, for a hybrid-search service.

At Preview: `AutoscalingMetric` for a metrics adapter that you install (GKE runs a managed adapter in its place), Agent
Gateway on GKE for a proxy that checks agent traffic into and out of the cluster, and Cloud Run sandboxes for a pool of
sandbox pods. The Agent Gateway Preview is in the Rapid channel and in two regions, and it covers agents in standard
Pods only, not agents in Agent Sandbox or on Agent Substrate. Policy on traffic *inside* the cluster is in a gated
Preview, by sign-up. A managed piece takes over the operation, not the design: Deferred does not make a tool idempotent,
and a spend cap does not replace the budget of a turn.

**What became dependable, and what did not.** The serving path did: GKE Inference Gateway is GA, managed DRANET became
GA in April, and llm-d reached 1.0 in October. The prefill/decode split behind the gateway is GA by Google's posts of
April; the GKE release notes and the gateway's pages do not name it (§8). Scale to zero is only partly there. It needs
GKE 1.37, which on 2026-12-27 was the default version on the Rapid channel only and was available on Regular, and the
metric without an adapter of your own is in Preview. Predicted latency-based routing, multi-cluster Inference Gateway
and `CapacityQuota` are in Preview as well.

**What is announced only.** TPU 8t and 8i ("coming soon") and Agent Compute Engine (no Preview yet) belong in a
paragraph on direction. The same caution applies to a stage that only a tool shows. A type that the Terraform provider
accepts, or a command in gcloud's GA track, is not proof of a launch stage: the provider took the `MICROVM` type two
weeks after its GA note, and `gcloud compute advice capacity` is a GA command for a feature that is still a Preview.

---

## 5. A Google Cloud route through the curriculum

This route is for an engineer who will build on Google Cloud. **Every step is complete at T0**; the T3 run is optional
and adds the product surface, not the concept. Module ids and hours are those of [`CURRICULUM.md`](CURRICULUM.md) §4.
The fourteen steps are about 90 hours at T0, plus 8 for the four modules that list a T3 step there. If batching and
the KV cache are new to you, do modules 04.1 to 04.3 first. The commands are in each lab's README; for the cost of the
optional runs, see [`COMPUTE.md`](COMPUTE.md) §5.4 and §7.

| Step | Modules | Read | Run at T0 | Optional run at T3, and what stops the bill |
|---:|---|---|---|---|
| 1 | **00.2 Capacity planning** (2 h) | The [formulas](00-foundations/gpu-capacity-planning/PRIMER.md#the-formulas-all-of-capacitypy-in-one-page) and [On Google Cloud](00-foundations/gpu-capacity-planning/PRIMER.md#on-google-cloud), which redoes the arithmetic in GSUs | [`01_capacity_practice`](00-foundations/gpu-capacity-planning/notebooks/01_capacity_practice.ipynb) | None. |
| 2 | **01.4 Loading, reliability and the cost of a token**, and **01.5 The landscape and getting hardware** (4 h) | Roofline [§6](01-hardware-gpu-fabric/roofline-and-fabric/PRIMER.md#6-storage-and-cold-start), [§8](01-hardware-gpu-fabric/roofline-and-fabric/PRIMER.md#8-the-cost-of-a-token) and [§10.1](01-hardware-gpu-fabric/roofline-and-fabric/PRIMER.md#101-on-google-cloud) | `roofline-core` and `gpu-bench-lab` notebooks 04 | One Spot L4 VM, [`gpu-bench-lab/deploy/gcp`](01-hardware-gpu-fabric/roofline-and-fabric/gpu-bench-lab/deploy/gcp/README.md). **Guard:** the VM powers itself off, `max_run_duration` deletes a hung run after an hour, and `bench-on-gcp.sh` destroys everything. |
| 3 | **02.4 Compatibility and containers**, and **02.5 Sharing and health** (6 h, +2 T3) | Runtime [§6](02-cuda-nccl-runtime/cuda-and-nccl/PRIMER.md#6-how-a-container-gets-a-gpu), [§7](02-cuda-nccl-runtime/cuda-and-nccl/PRIMER.md#7-sharing-a-gpu) and [§8](02-cuda-nccl-runtime/cuda-and-nccl/PRIMER.md#8-health-and-observability) | `cuda-nccl-core` 04–05, `cuda-nccl-lab` 05–06 | [`cuda-nccl-lab/deploy/gcp`](02-cuda-nccl-runtime/cuda-and-nccl/cuda-nccl-lab/deploy/gcp/README.md), then its `deploy/gke`. **Guard:** GPU pools start from zero; delete the namespace, then `terraform destroy`. |
| 4 | **03.5 Getting capacity and starting fast** (2 h, +2 T3) | Scheduling [§7](03-kubernetes-gpu/gpu-scheduling/PRIMER.md#7-getting-capacity), [§8](03-kubernetes-gpu/gpu-scheduling/PRIMER.md#8-startup-latency) and [On Google Cloud](03-kubernetes-gpu/gpu-scheduling/PRIMER.md#on-google-cloud) | `k8s-gpu-core` 05, `k8s-gpu-lab` 04 | [`k8s-gpu-lab/deploy/gcp`](03-kubernetes-gpu/gpu-scheduling/k8s-gpu-lab/deploy/gcp/README.md). **Guard:** the Spot pool scales from zero, the flex-start pool is off, and `terraform destroy` removes it all in one pass. |
| 5 | **04.7 Parallelism, LoRA, measurement and deployment** (3 h, +2 T3) | Engine [§11](04-inference-engine/serving-engine/PRIMER.md#11-measuring-an-engine), [§12](04-inference-engine/serving-engine/PRIMER.md#12-engines-and-where-to-run-them) and [On Google Cloud](04-inference-engine/serving-engine/PRIMER.md#on-google-cloud) | `vllm-serving-lab` 03 and 06, on the fake server | [`cloud-run`](04-inference-engine/serving-engine/vllm-serving-lab/deploy/gcp/cloud-run/README.md). **Guard:** `min_instances = 0` and `max_instances = 1`; an idle GPU instance still bills for up to 10 minutes. |
| 6 | **04.9.5 Choosing and shipping a scheme** (5.5 h) | Quantization [§10](04-inference-engine/quantization/PRIMER.md#10-choosing-a-scheme) and [On Google Cloud](04-inference-engine/quantization/PRIMER.md#on-google-cloud), which adds the machine family to the decision table | `quant-core` 05, `quant-lab` 02 and 05 | [`quant-lab/deploy/gcp`](04-inference-engine/quantization/quant-lab/deploy/gcp/README.md), the service of step 5 with a quantized model. **Guard:** the same. |
| 7 | **05.2 Cache-aware routing**, **05.3 Autoscaling on the right signal** and **05.6 Many models, and the Kubernetes-native stack** (8 h, +2 T3) | Orchestration [§2](05-orchestrator/serving-orchestration/PRIMER.md#2-routing-signals-and-algorithms), [§4](05-orchestrator/serving-orchestration/PRIMER.md#4-autoscaling) and [§9](05-orchestrator/serving-orchestration/PRIMER.md#9-the-kubernetes-native-stack-september-2026) | `orchestrator-core` 02–03, `inference-gateway-lab` 02–05 | [`terraform`](05-orchestrator/serving-orchestration/inference-gateway-lab/deploy/gcp/terraform/README.md), then [`deploy/gke`](05-orchestrator/serving-orchestration/inference-gateway-lab/deploy/gke/README.md). **Guard:** the installed HPA keeps one L4 node up, so run `uninstall.sh` and `terraform destroy` when you stop. |
| 8 | **06.1 Scaling by bounding tokens**, **06.2 The turn as the unit of work** and **06.3 Rate limits, retries, breakers, admission** (5 h) | Scaling [§3.5](06-gateway/scaling-admission-cost/agentic-scaling-lab/docs/01-scaling-primer.md#35-provisioned-throughput), [§5.1](06-gateway/scaling-admission-cost/agentic-scaling-lab/docs/01-scaling-primer.md#51-quota-strategy-and-client-side-smoothing) and [§5.3](06-gateway/scaling-admission-cost/agentic-scaling-lab/docs/01-scaling-primer.md#53-admission-control-and-graceful-degradation) | `agentic-scaling-lab` 01–03 | None; [the mapping](06-gateway/scaling-admission-cost/agentic-scaling-lab/docs/04-gcp-mapping.md) lists the settings. |
| 9 | **06.6 Identity and policy for agents** (12 h) | Identity [§3](06-gateway/identity-security/agentic-identity-gcp-lab/docs/primer.md#3-the-identity-model-for-agents), [§4](06-gateway/identity-security/agentic-identity-gcp-lab/docs/primer.md#4-authorization-patterns) and [§10](06-gateway/identity-security/agentic-identity-gcp-lab/docs/primer.md#10-gcp-mapping-and-the-reference-architecture) | `agentic-identity-core`, then the lab's notebooks 01–09 | [`infra/terraform`](06-gateway/identity-security/agentic-identity-gcp-lab/infra/terraform/README.md). **Guard:** Agent Gateway, VPC Service Controls and the org policies are off by default; turn on one at a time, then `terraform destroy`. |
| 10 | **06.7.4 Tokens: limits, metering and chargeback** (4 h) | Gateway [§4](06-gateway/llm-gateway/PRIMER.md#4-streaming-aware-rate-limits), [§5](06-gateway/llm-gateway/PRIMER.md#5-metering-tracing-and-chargeback) and [§9.3](06-gateway/llm-gateway/PRIMER.md#93-on-google-cloud) | `gateway-core` 04, `gateway-lab` 04 | [`gateway-lab/deploy/gcp`](06-gateway/llm-gateway/gateway-lab/deploy/gcp/README.md), in front of the service of step 5. **Guard:** zero minimum instances; the GPU upstream is the bill. |
| 11 | **07.2 The platform** (20 h) | The lab's [On Google Cloud](07-application-agent-framework/agent-fundamentals/gcp-agent-platform-lab/README.md#on-google-cloud) and its map to ADK, [`LAB_TO_ADK.md`](07-application-agent-framework/agent-fundamentals/gcp-agent-platform-lab/docs/LAB_TO_ADK.md) | `gcp-agent-platform-lab` 00–14, on a scripted model | None; a Gemini key is optional. |
| 12 | **07.5.4 Egress, secrets and the agent**, and **07.5.5 Pools, cost and GKE Sandbox** (5.5 h) | Sandbox [§4](07-application-agent-framework/sandboxed-execution/PRIMER.md#4-network-and-secrets), [§6](07-application-agent-framework/sandboxed-execution/PRIMER.md#6-latency-throughput-and-cost-per-action) and [On Google Cloud](07-application-agent-framework/sandboxed-execution/PRIMER.md#on-google-cloud) | `sandbox-core` 04–05, `sandbox-lab` 03–05 | [`sandbox-lab/deploy/gcp`](07-application-agent-framework/sandboxed-execution/sandbox-lab/deploy/gcp/README.md). **Guard:** no GPU and no NAT, a gVisor pool from zero, `terraform destroy`. |
| 13 | **07.3 Durable, long-running agents** (10 h) | Durable [§3](07-application-agent-framework/long-running-durable/PRIMER.md#3-the-five-invariants), [§5](07-application-agent-framework/long-running-durable/PRIMER.md#5-gcp-building-blocks--and-the-numbers-that-decide-the-design) and [§6](07-application-agent-framework/long-running-durable/PRIMER.md#6-three-reference-architectures) | `lra-core` 01–03, `lra-gcp` 00–05 | [`lra-gcp`](07-application-agent-framework/long-running-durable/lra-gcp/README.md), with `scripts/deploy.sh`. **Guard:** both services scale to zero, but the scheduler keeps sending ticks until `terraform destroy`. |
| 14 | **07.6.4 Consolidation, forgetting and deletion** (3 h) | Memory [§7](07-application-agent-framework/agent-memory/PRIMER.md#7-consolidation-forgetting-and-deletion) and [On Google Cloud](07-application-agent-framework/agent-memory/PRIMER.md#on-google-cloud) | `memory-core` 04, `memory-lab` 04–05 | [`memory-lab/deploy/gcp`](07-application-agent-framework/agent-memory/memory-lab/deploy/gcp/README.md), commands that the lab prints and you run. **Guard:** Cloud SQL bills by the hour while it exists, so delete the instance. |

---

## 6. Running the labs on Google Cloud

The repository has eight Terraform roots. On 2026-12-27 `terraform validate` passed on all eight with Terraform 1.17.3
and the google and google-beta providers 8.12.0. **Nobody ran `terraform apply`**: validation proves the schema, not
the quota, the zone or the behaviour. Read the plan before you apply it.

| Lab | Root | What it creates | Cheapest default | Checked 2026-12-27 |
|---|---|---|---|---|
| 01 `gpu-bench-lab` | [`deploy/gcp/terraform`](01-hardware-gpu-fabric/roofline-and-fabric/gpu-bench-lab/deploy/gcp/terraform/) | one GPU VM that runs the suite, a results bucket, a VPC | Spot `g2-standard-4`, one-hour limit | valid; not applied |
| 02 `cuda-nccl-lab` | [`deploy/gcp/terraform`](02-cuda-nccl-runtime/cuda-and-nccl/cuda-nccl-lab/deploy/gcp/terraform/) | a zonal GKE cluster, pools with one and two L4s, optional time-sharing and MIG pools, DCGM metrics | Spot, GPU pools from zero, optional pools off | valid, one deprecation warning; not applied |
| 03 `k8s-gpu-lab` | [`deploy/gcp/terraform`](03-kubernetes-gpu/gpu-scheduling/k8s-gpu-lab/deploy/gcp/terraform/) | a zonal GKE cluster, an L4 pool, optional flex-start and shared pools, a weights bucket | Spot, GPU pool from zero, optional pools off | valid, one deprecation warning; not applied |
| 04 `vllm-serving-lab` | [`cloud-run/terraform`](04-inference-engine/serving-engine/vllm-serving-lab/deploy/gcp/cloud-run/terraform/) | a private Cloud Run service with one L4, optionally a weights bucket | zero minimum instances, one maximum | valid; not applied |
| 05 `inference-gateway-lab` | [`deploy/gcp/terraform`](05-orchestrator/serving-orchestration/inference-gateway-lab/deploy/gcp/terraform/README.md) | a zonal GKE cluster with the Gateway API, a proxy-only subnet, an L4 pool | Spot, GPU pool from zero | valid, one deprecation warning; not applied |
| 06 `agentic-identity-gcp-lab` | [`infra/terraform`](06-gateway/identity-security/agentic-identity-gcp-lab/infra/terraform/README.md) | identities, Auth Manager, an MCP server on Cloud Run, Model Armor, an audit sink; optional gateway and perimeter | scale to zero, optional parts off | valid; not applied |
| 07 `lra-gcp` | [`infra/terraform`](07-application-agent-framework/long-running-durable/lra-gcp/infra/terraform/) | two Cloud Run services, Firestore, a Cloud Tasks queue, Pub/Sub, Cloud Scheduler, a workflow | scale to zero, no BigQuery sink | valid; not applied |
| 07 `sandbox-lab` | [`deploy/gcp/terraform`](07-application-agent-framework/sandboxed-execution/sandbox-lab/deploy/gcp/terraform/) | a zonal GKE cluster with private nodes, a gVisor pool, an image registry | no GPU, Spot pool from zero, no NAT | valid, one deprecation warning; not applied |

The warning is for `remove_default_node_pool`, deprecated since provider 8.9.0 and still working. On GKE
1.36.4-gke.1469000 and later, a cluster can be created with `initial_node_count = 0` instead `(verify)`. The default
region is `us-central1`, except in `lra-gcp`, which uses `asia-southeast1`.

**Labs that reuse another lab's Terraform.** The thinking, distillation and quantization labs change the model and
flags of the 04 Cloud Run service; the MoE lab runs on 02's cluster; the gateway lab puts itself in front of 04's or
05's vLLM; and the memory lab prints `gcloud` commands and takes its model from 04.

**Before the first GPU.** GPUs need a paid billing account and quota, which often starts at zero. Ask for it well
before the session: [`COMPUTE.md` §5.1](COMPUTE.md#51-before-the-first-gpu).

**Prices.** USD per hour for the whole machine, us-central1, read on 2026-12-27 `(verify)`. The Spot price depends on
the region and can change once a day:

| Machine | On demand | Spot | DWS flex-start |
|---|---:|---:|---:|
| `g2-standard-4` (1 L4) | \$0.71 | \$0.42 | no discount |
| `g2-standard-24` (2 L4) | \$2.00 | \$1.20 | no discount |
| `g4-standard-48` (1 RTX PRO 6000) | \$4.50 | \$1.78 | \$2.25 |
| `a2-highgpu-1g` (1 A100 40 GB) | \$3.67 | \$2.20 | \$2.00 |
| `a3-highgpu-8g` (8 H100) | \$88.49 | \$52.70 | \$38.32 |
| `a3-ultragpu-8g` (8 H200) | \$84.81 | \$50.87 | \$42.40 |
| `a4-highgpu-8g` (8 B200) | not listed | \$43.60 | \$64.44 |

Google's machine page says that A3 Ultra and A4 VMs cannot be created on demand: you get them on Spot, with flex-start,
in calendar mode or as a capacity block. So read the on-demand price of A3 Ultra as a list price, not as an offer
`(verify)`.

The other shapes, and how hard each is to obtain, are in [`COMPUTE.md`
§5.2](COMPUTE.md#52-gpus-on-gcp-shapes-prices-obtainability). What bills while a lab is idle, such as the system pool,
the load balancer and Cloud SQL, is in [§5.4](COMPUTE.md#54-what-the-labs-create-and-what-bills-besides-the-gpu).

**Three habits keep a session cheap.** Finish the T0 path first and write down the numbers you expect. Give everything
an end: a maximum run duration on a VM, zero minimum instances on Cloud Run, zero minimum nodes on a GPU pool. Then
run `terraform destroy` and sweep for leftovers. The commands are in [`COMPUTE.md`
§8](COMPUTE.md#8-cost-safety-habits).

---

## 7. In a design review

**Cloud Run GPUs or GKE for one model?** Decide on idle time and on GPUs per replica. A Cloud Run instance has one
GPU, bills per second while it exists and scales to zero, so it fits one model with long idle periods; the lab's
service costs about \$1.42 per hour while an instance is up `(verify)`. GKE fits tensor parallelism, Spot capacity,
and several replicas behind a router that sees their prefix caches. See engine [On Google
Cloud](04-inference-engine/serving-engine/PRIMER.md#on-google-cloud).

**Spot, flex-start or a reservation?** Ask what an interruption destroys. Stateless replicas and work with checkpoints
take Spot. A gang loses all its progress when one node goes, so it takes DWS flex-start, which starts every node
together and then does not preempt them for up to seven days. For H100s in us-central1 flex-start was also cheaper
than Spot on 2026-12-27 (\$4.79 against \$6.59 per GPU-hour, `(verify)`). Calendar mode fits a known date, and a
reservation fits a steady base that you pay for whether you use it or not. See scheduling
[§7.2](03-kubernetes-gpu/gpu-scheduling/PRIMER.md#72-obtainability) and [On Google
Cloud](03-kubernetes-gpu/gpu-scheduling/PRIMER.md#on-google-cloud).

**Which gateway does what?** Ask what each one decides. Agent Gateway decides whether this agent may call this model,
tool or agent, from its identity and policy (GA; a Preview on GKE). Apigee decides whether this app has
quota left, across many providers, and can answer from a semantic cache. GKE Inference Gateway decides which replica
of your own model takes the request; the check found no virtual keys or token limits in it. Model Armor is not a
gateway: it is a content check, placed at Agent Gateway, at GKE Inference Gateway or on the model call. A design can
use all of them, at different points of one request. See gateway
[§9.3](06-gateway/llm-gateway/PRIMER.md#93-on-google-cloud) and
[§1.2](06-gateway/llm-gateway/PRIMER.md#12-the-split-gateway-router-engine).

**Where does an agent run: Agent Runtime, Cloud Run or GKE?** The state lives outside the process on all three, so the
question is who operates the process. Agent Runtime gives a managed host with Sessions and Memory Bank and no container
to own, and it is GA. But wake-ups must come from outside. Cloud Run gives your container, trigger routes and scale to
zero, with a request limit of 60 minutes. Choose GKE when the agent needs node-level control, such as its own sandbox
pool. See durable [§6](07-application-agent-framework/long-running-durable/PRIMER.md#6-three-reference-architectures)
and the platform lab's [On Google
Cloud](07-application-agent-framework/agent-fundamentals/gcp-agent-platform-lab/README.md#on-google-cloud).

**gVisor or a microVM for model-written code?** gVisor puts a user-space kernel between the code and the host; a microVM
gives the code its own guest kernel behind the hypervisor. Start with GKE Sandbox type `GVISOR`, which is GA and runs on
ordinary nodes. `MICROVM` is GA from GKE 1.37.0-gke.4713000 (2026-10-07). It needs Standard nodes of an x86 machine
series with nested virtualization, and it takes no GPUs, TPUs, E2 or Arm machines. Neither one closes the network: that
is the job of a default-deny policy and an egress proxy. See sandbox
[§2](07-application-agent-framework/sandboxed-execution/PRIMER.md#2-the-isolation-ladder) and
[§4](07-application-agent-framework/sandboxed-execution/PRIMER.md#4-network-and-secrets).

**GKE Sandbox, Agent Sandbox or Cloud Run sandboxes?** They differ in who owns the pool. GKE Sandbox is a runtime for
your pods, so you own the pool, the image and the policy. GKE Agent Sandbox adds a warm pool and a claim on top of it,
and Agent Substrate suspends agents that are mostly idle. The Agent Sandbox of the Gemini platform is a managed
service with no pool. Cloud Run sandboxes run inside the instance of a service you already have, while you accept a
Preview. See sandbox [On Google Cloud](07-application-agent-framework/sandboxed-execution/PRIMER.md#on-google-cloud).

**Provisioned Throughput or pay-as-you-go?** It is a utilisation question. For Gemini 3.5 Flash, the primer's worked
model, a one-year term breaks even at 75 % utilisation and a three-month term at 90 %; a one-week or one-month term
never costs less than pay-as-you-go. So commit for the base load, let peaks spill over, and send turns that no user
waits for to the Deferred tier at half price. A short term still has a use: it buys isolation from the shared pool.
See scaling
[§3.5](06-gateway/scaling-admission-cost/agentic-scaling-lab/docs/01-scaling-primer.md#35-provisioned-throughput).

**A managed open model or your own GPUs?** Compare the price per token with the tokens your GPU really writes. In the
primer's example, gpt-oss-120b costs \$0.36 per million output tokens as a managed model, and one RTX PRO 6000
deployment costs \$5.17 per hour. The GPU must then write about 4,000 output tokens per second, all day, to match it
`(verify)`. Counting the input tokens lowers that bar, and idle hours raise it. Deploy the weights yourself when the
model is not on the list or when you adapted it. See landscape [On Google
Cloud](00-foundations/model-landscape/open-weight-llms-primer.md#on-google-cloud).

**When is a TPU the answer?** When the batch is large enough to use its FLOPs, the model is one the plugin supports,
and the job needs many chips in one domain without a NIC in the path: a torus joins 256 to 9,216 chips. Ironwood is
available, and `vllm-torchtpu` runs vLLM's PyTorch models on it as an open-source plugin. TPU 8t and 8i are announced,
so do not plan capacity on them. Small-batch decode gains nothing from a high ridge. No lab here uses a TPU. See
roofline
[§9](01-hardware-gpu-fabric/roofline-and-fabric/PRIMER.md#9-the-accelerator-landscape-september-2026-snapshot) and
engine [§12](04-inference-engine/serving-engine/PRIMER.md#12-engines-and-where-to-run-them).

**Can the model pool scale to zero?** Yes, if something outside the pool still counts demand, because a pool with no
replicas exports no metrics. On GKE 1.37 the HPA accepts `minReplicas: 0` with an external metric; on an older
cluster, use KEDA. For a pool that goes to zero, turn on the router's `flowControl` gate and scale on its queue. The
price is a cold start for the first caller, and nobody has run this combination for this repository. See orchestration
[§4.4](05-orchestrator/serving-orchestration/PRIMER.md#44-scale-to-zero-and-keda).

**How do you shorten a cold start?** Split it into terms and attack the largest. Capacity buffers or warm nodes remove
the wait for a node, image streaming the image pull, and parallel reads from Cloud Storage the weight load. Pod
snapshots replace the engine start: Google reports 15 s for an 8B model and 37 s for a 70B model `(verify)`. They need
gVisor and one GPU per pod, with more only on L4, and they do not support the Cloud Storage FUSE CSI sidecar. See
scheduling [§8](03-kubernetes-gpu/gpu-scheduling/PRIMER.md#8-startup-latency).

**How does an agent act for a user?** It carries a token that names both. The user is the subject and the agent the
actor, for one audience, with a short life, and the tool server checks all of it. On Google Cloud, Agent Identity
gives the agent its own principal and Auth Manager brokers the user's consent. Actor tokens in Workload Identity
Federation, which put the agent in the `act` claim, are in Preview. See identity
[§4.3](06-gateway/identity-security/agentic-identity-gcp-lab/docs/primer.md#43-scoped-credential-per-tool-call), and
§3.5 there for the standards.

---

## 8. Verify list — 2026-12-27

The check of 2026-12-27 read 53 claims about a stage, a limit or a date at the source, after a first pass that had only
search extracts for them (§1 says how). The pages confirmed 29 as first written and 11 in part, and they corrected 3.
For the other 10, two Google sources disagree: a blog post and a release note about a date, or a post, a price page or a
gcloud track and the documentation about a fact. The verifiers of those edits and the main session then read the release
notes for launches that had no tag. Eleven of them had the date of a tool or of a post, or no stage; the timeline and
the primers now have the dates of the release notes. The tables above state the result. This list keeps what is still
open after that: two sources that disagree about more than a date, a stage or a day that no page states, and prices.
Read the named page before a design depends on one. A stage in a table that this check did not read can still have the
date of a tool or of a post.

| Claim | What is open | Page to read |
|---|---|---|
| **07.** The GA date of GKE Agent Sandbox | two Google sources: May 2026 (Google's monthly digest, and the add-on's gcloud flag of 2026-05-27) and 2026-11-12 (GKE release notes, with the open source installation). The migration page calls the managed add-on a "legacy add-on (not recommended)" | [GKE release notes](https://docs.cloud.google.com/kubernetes-engine/docs/release-notes) and the [migration page](https://docs.cloud.google.com/kubernetes-engine/docs/how-to/migrate-agent-sandbox-legacy-addon) |
| **07.** Agent Substrate on Arm machines | the documentation says x86 worker nodes only; the launch post of 2026-09-15 names Axion | the [launch post](https://cloud.google.com/blog/products/containers-kubernetes/agent-substrate-available-on-gke) and the page [about Agent Substrate](https://docs.cloud.google.com/kubernetes-engine/ai-ml/about-agent-substrate) |
| **07.** The stage of Agent Runtime query jobs of up to seven days | the release note of 2026-04-22 is a change with no stage, and the how-to has no Preview label | the Gemini platform [release notes](https://docs.cloud.google.com/gemini-enterprise-agent-platform/release-notes) |
| **06.** Agent Anomaly Detection is GA | a Google post of 2026-12-10 announces GA; the documentation page (2026-12-23) still shows a Preview for approved users | the [Agent Anomaly Detection overview](https://docs.cloud.google.com/gemini/platform/agent-anomalies-overview) |
| **06.** A perimeter rule on the name of an MCP tool | Google's post of June 2026 names `mcp.toolName` and `mcp.method`, with the example of a Workspace MCP server; the documentation (2026-12-16) lists only `mcp.is_mcp`, `mcp.tool.is_read_only` and `request.auth.oauth.client_id`, and it says "You can't use VPC Service Controls to control access to non-Google Cloud MCP servers" | the page [Control MCP use in a VPC Service Controls perimeter](https://docs.cloud.google.com/mcp/control-mcp-use-vpc-sc-perimeter) |
| **06.** Agent Identity on Cloud Run is a Preview | Cloud Run's page and its release note of 2026-09-01 say Preview; the IAM overview lists Cloud Run with no stage mark | the IAM [Agent Identity overview](https://docs.cloud.google.com/iam/docs/agent-identity-overview) |
| **06, 00.** Gemini 4 Hydrogen takes the Deferred tier | the documentation lists it; the price page says that it does not | the [Deferred tier page](https://docs.cloud.google.com/gemini/platform/models/deferred-tier) and the [price page](https://cloud.google.com/gemini-enterprise-agent-platform/generative-ai/pricing) |
| **05.** The stage of the KV tiers; a GA of multi-cluster Inference Gateway | no page gives a stage for the tiers. A post of 2026-03-17 announces the multi-cluster preview, and the documentation has no stage label | the [multi-cluster set-up page](https://docs.cloud.google.com/kubernetes-engine/docs/how-to/setup-multicluster-inference-gateway) |
| **05.** Prefill/decode disaggregation behind GKE Inference Gateway is GA | two Google posts of Next '26 say so: the networking post of 2026-04-22 ("GA") and the summary of 2026-04-25 (item 164, "Now GA"); the GKE release notes and the gateway's pages do not name disaggregated serving | the [networking post](https://cloud.google.com/blog/products/networking/whats-new-in-cloud-networking-at-next26), the [summary](https://cloud.google.com/blog/topics/google-cloud-next/google-cloud-next-2026-wrap-up) and the [concept page](https://docs.cloud.google.com/kubernetes-engine/docs/concepts/about-gke-inference-gateway) |
| **03.** The day of the `CapacityQuota` Preview | its page (2026-12-16) shows the Preview, but no release note dates it; Google's digest of 2026-12-22 names it | the page on [capacity quotas](https://docs.cloud.google.com/kubernetes-engine/docs/how-to/configure-capacity-quotas) |
| **02.** The stage of GPU Health Recovery | "Preview" is the mark of a module in Google's Cluster Toolkit on GitHub; the documentation and the release notes do not list it | the Cluster Toolkit repository |
| **01.** A5X: the allowlist, and the memory bandwidth of its GPU | the machine page asks for a reservation through the account team, and "allowlist" comes from a Cluster Toolkit blueprint. The same page prints 22 TBps for the Rubin GPU; the primers use NVIDIA's 19.2 TB/s | [accelerator-optimized machines](https://docs.cloud.google.com/compute/docs/accelerator-optimized-machines) |
| **01.** Capacity advice is GA | the command is in gcloud's GA track (2026-10-13), but the guide marks the feature a Preview: for Spot VMs from 2026-06-15, for flex-start from 2026-12-18 | the guide [View resource availability](https://docs.cloud.google.com/compute/docs/instances/view-vm-availability) |
| **01.** DWS flex-start prices | Google's two price pages differ: \$4.79 and \$5.73 per H100-hour | [accelerator prices](https://cloud.google.com/products/compute/pricing/accelerator-optimized) and [DWS prices](https://cloud.google.com/products/dws/pricing) |
| **00.** The RL SDK of GKE Agent Sandbox is GA | a Google post says GA; the SDK's changelog in agent-sandbox v1.0.15 says `0.1.0.dev0`, and the GKE release notes have no entry | the changelog of the SDK in the `kubernetes-sigs/agent-sandbox` repository |

Sources of the check: Google Cloud's blog, product and pricing pages, the gcloud release notes (594.0.0), the changelog
of the Terraform google provider (8.12.0), and the repositories of llm-d, vLLM and its TPU plugins, ADK, Kueue and
Google's Cluster Toolkit. The source check added 132 pages, 114 of them on `docs.cloud.google.com`: the documentation of
each product and its release notes. Each primer lists its own under "Sources", and
[`tools/orchestration/facts/2026-12-27-refresh.md`](tools/orchestration/facts/2026-12-27-refresh.md) is the full record.
