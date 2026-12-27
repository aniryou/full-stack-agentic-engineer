# %% [markdown]
# # 05 · GKE Inference Gateway
#
# **Tier:** T3. A deployment needs a GCP project with billing, L4 quota and ~an hour of an L4 Spot VM.
# This notebook itself runs offline (T0). It examines the Terraform and the manifests in `deploy/`,
# and it builds the Kubernetes objects in Python. Then it validates them against the upstream CRD
# schemas and prints the plan. Nothing here calls Google Cloud unless you set `IGW_GKE=1` (read-only `kubectl`).
#
# ## The one-minute version
#
# On GKE, the router of notebooks 01–04 has two parts. Google manages the Gateway and its load balancer.
# You install and operate the endpoint picker (EPP):
#
# ```
# client ─HTTP─▶ Gateway (gke-l7-regional-external-managed: a regional external Application LB,
#                │          Envoy proxies in the VPC's proxy-only subnet)
#                ├─ HTTPRoute  /  ─▶ backendRef: InferencePool vllm-qwen   (not a Service)
#                │                     ├─ selector app=vllm-qwen, targetPorts [8000]  → vLLM pods on L4 Spot
#                │                     └─ endpointPickerRef vllm-qwen-epp:9002        → llm-d EPP (ext-proc)
#                └─ per request: LB ──ext-proc──▶ EPP: "which pod?" (prefix/queue/KV scores) ──▶ pod
# Managed Prometheus scrapes vLLM /metrics (PodMonitoring) → Custom Metrics Adapter → HPA on waiting + running
# InferenceObjective premium(100) / standard(0) / batch(-10) ← header x-llm-d-inference-objective
# ```
#
# Terraform owns the cluster (zonal, Gateway API on, Managed Prometheus on) and the proxy-only subnet.
# It also owns a node pool of L4 Spot nodes that autoscales from 0 to 2. Helm installs the EPP. From the same
# values, it also installs the InferencePool and the InferenceObjectives. Plain manifests add vLLM, the
# Gateway/HTTPRoute, the PodMonitoring and the HPA. Background: [PRIMER §9 The Kubernetes-native stack, September 2026 and
# §10 Where to run it](../../PRIMER.md).

# %%
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import yaml

from igwlab import k8s

LAB = Path.cwd().resolve()
while not (LAB / "igwlab").exists():
    LAB = LAB.parent
DEPLOY = LAB / "deploy"

# %% [markdown]
# ## The Terraform, resource by resource

# %%
tf = {p.name: p.read_text() for p in sorted((DEPLOY / "gcp/terraform").glob("*.tf"))}
for name, text in tf.items():
    for kind, rname in re.findall(r'^resource "([a-z0-9_]+)" "([a-z0-9_]+)"', text, re.M):
        print(f"{name:<14} {kind:<32} {rname}")
defaults = dict(re.findall(r'variable "([a-z_]+)" \{[^}]*?default\s+=\s+("[^"]*"|\d+|true|false)', tf["variables.tf"], re.S))
print("\ncheap defaults:", {k: defaults[k] for k in ("zone", "gpu_machine_type", "gpu_type", "gpu_spot", "gpu_max_nodes", "release_channel")})

# %% [markdown]
# Note these things:
#
# - The cluster is **zonal** (one control plane zone).
# - The GPU pool has `min_node_count = 0`. Thus no GPU VM exists until a vLLM pod is pending.
# - `spot = true`.
# - GKE installs the NVIDIA driver (`gpu_driver_version = "DEFAULT"`).
# - `gateway_api_config` installs the Gateway API and the GatewayClasses of GKE.
# - A regional Application Load Balancer runs its Envoys in the **proxy-only subnet**
#   (`purpose = "REGIONAL_MANAGED_PROXY"`). Without this subnet, the Gateway never gets an address.
#
# ## The Kubernetes objects, built and checked offline
#
# `igwlab.k8s` builds each object. `k8s.check()` validates it against the snapshots of the upstream
# CRD schemas in `igwlab/crds/`:
#
# - InferencePool v1 from GIE v1.6.2,
# - InferenceObjective v1 from llm-d-router v1.1.0, and the deprecated v1alpha2, because the Helm chart
#   of v1.1.0 still renders it,
# - Gateway/HTTPRoute v1 from Gateway API v1.6.2,
# - PodMonitoring v1 from GMP.

# %%
schemas = k8s.load_schemas()
print("schemas:", [f"{k} ({v})" for v, k in schemas])
for f in ("gke/gateway.yaml", "gke/podmonitoring-vllm.yaml", "gke/rendered/inferencepool.yaml",
          "gke/rendered/inferenceobjectives.yaml"):
    print(f"{f:<42}", {f"{kind}/{name}": errs or "valid" for (kind, name), errs in k8s.check_file(DEPLOY / f, schemas).items()})

# %% [markdown]
# ## Exercise 5.1 — what the API server catches, and what it lets through
#
# A schema check stops some mistakes at `kubectl apply`. Other mistakes apply with no error and break
# the data path. The next cell shows six variants of the objects of the lab. The shipped objects are
# in `deploy/gke/`: the InferencePool as the chart renders it, and the HTTPRoute in `gateway.yaml`.
# The vLLM pods have the label `app: vllm-qwen`. For each variant, predict one of these results:
#
# * `"rejected"`: the API server refuses it (CRD schema or CEL rule).
# * `"no-endpoints"`: it applies, but the pool contains no pod. Thus every request fails.
# * `"no-epp"`: it applies and traffic flows, but the load balancer never asks the EPP. Thus there is
#   no prefix affinity, no queue awareness, and no objectives or shedding.
# * `"ok"`.

# %%
import copy

pool = yaml.safe_load((DEPLOY / "gke/rendered/inferencepool.yaml").read_text())
route = [d for d in yaml.safe_load_all((DEPLOY / "gke/gateway.yaml").read_text()) if d["kind"] == "HTTPRoute"][0]

def variant(obj, edit):
    o = copy.deepcopy(obj)
    edit(o["spec"])
    return o

described = {
    "A": ("InferencePool, endpointPickerRef.failureMode: FailClosed (the chart README's spelling)",
          variant(pool, lambda s: s["endpointPickerRef"].update(failureMode="FailClosed"))),
    "B": ("InferencePool, 9 targetPorts 8000-8008 (one per data-parallel rank)",
          variant(pool, lambda s: s.update(targetPorts=[{"number": 8000 + i} for i in range(9)]))),
    "C": ("InferencePool, endpointPickerRef without a port",
          variant(pool, lambda s: s["endpointPickerRef"].pop("port"))),
    "D": ("InferencePool, selector app: vllm",
          variant(pool, lambda s: s["selector"].update(matchLabels={"app": "vllm"}))),
    "E": ("HTTPRoute, backendRefs: [{name: vllm-qwen-svc, port: 8000}] (a Service selecting the vLLM pods)",
          variant(route, lambda s: s["rules"][0].update(backendRefs=[{"name": "vllm-qwen-svc", "port": 8000}]))),
    "F": ("HTTPRoute as shipped (backendRef group inference.networking.k8s.io, kind InferencePool)", route),
}
variants = {k: obj for k, (_, obj) in described.items()}
for k, (text, _) in described.items():
    print(k, text)

# %% exercise
verdicts = {}          # {"A": ..., ..., "F": ...}
### BEGIN SOLUTION
verdicts = {"A": "rejected",       # failureMode enum is FailOpen | FailClose
            "B": "rejected",       # targetPorts: 1..8 items
            "C": "rejected",       # CEL: a Service endpointPickerRef needs a port
            "D": "no-endpoints",   # valid, but selects no pod: the EPP has nothing to pick -> errors
            "E": "no-epp",         # group/kind default to core Service: the LB balances on its own
            "F": "ok"}
### END SOLUTION

# %% check
vllm_labels = next(yaml.safe_load_all((DEPLOY / "gke/vllm.yaml").read_text()))["spec"]["template"]["metadata"]["labels"]
for k, obj in variants.items():
    errs = k8s.check(obj, schemas)
    assert (verdicts[k] == "rejected") == bool(errs), (k, verdicts[k], errs)
    if obj["kind"] == "InferencePool" and not errs:
        selects = all(vllm_labels.get(a) == b for a, b in obj["spec"]["selector"]["matchLabels"].items())
        assert (verdicts[k] == "no-endpoints") == (not selects), k
    if obj["kind"] == "HTTPRoute":
        ref = obj["spec"]["rules"][0]["backendRefs"][0]
        assert (verdicts[k] == "no-epp") == (ref.get("kind", "Service") != "InferencePool"), k
print("rejections:", {k: k8s.check(o, schemas) for k, o in variants.items() if k8s.check(o, schemas)})
print("✅ the schema stops A-C at apply time; D and E apply cleanly and fail later — that is what the"
      " route/pool status conditions and a smoke request are for")

# %% [markdown]
# ## Exercise 5.2 — pick the failure mode
#
# `endpointPickerRef.failureMode` decides what the load balancer does when it cannot reach the EPP.
# `FailOpen` sends the request to a pod of the pool and does not ask the EPP. `FailClose` fails the
# request. Select the mode for each pool. Then find the reason for each choice (the solution states
# the reasons):
#
# * `"chat"`: every pod serves the same model. The product prefers a slower answer to an error.
# * `"adapters"`: requests name LoRA adapters. Only some pods load each adapter, and they load it
#   statically (`--lora-modules`). It is the LoRA affinity of the EPP that sends a request to a pod
#   that has its adapter. A pod without the adapter answers 404 "model does not exist".

# %% exercise
failure_mode = {}      # {"chat": "FailOpen" | "FailClose", "adapters": ...}
### BEGIN SOLUTION
failure_mode = {"chat": "FailOpen",       # any pod gives a correct answer; the EPP only makes it faster
                "adapters": "FailClose"}  # a blind pick is usually WRONG (404), not slow; a fast 503 is
                                          # retryable and pages someone, a 404 looks like a client bug
### END SOLUTION

# %% check
assert failure_mode == {"chat": "FailOpen", "adapters": "FailClose"}, failure_mode
shipped = pool["spec"]["endpointPickerRef"]["failureMode"]
print(f"✅ FailOpen when routing only optimizes, FailClose when it decides correctness. The lab ships "
      f"{shipped}: one base model, so FailOpen would also be defensible — and either way run 2+ EPP replicas.")

# %% [markdown]
# ## From Prometheus series to an HPA metric name
#
# Managed Service for Prometheus stores a scraped series `NAME` of kind `KIND` in Cloud Monitoring as
# the metric type `prometheus.googleapis.com/NAME/KIND`. The Custom Metrics Stackdriver Adapter gives
# metric types to the HPA, and it replaces `/` with `|`. The README of the adapter says so. The
# manifest has a VERIFY mark on the GMP name format. The shipped HPA uses two of these metric types:

# %%
hpa = yaml.safe_load((DEPLOY / "gke/hpa.yaml").read_text())
for m in hpa["spec"]["metrics"]:
    name = m["pods"]["metric"]["name"]
    assert name == f"prometheus.googleapis.com/{name.split('|')[1]}/gauge".replace("/", "|")
    print(f"{name:<58} target {m['pods']['target']['averageValue']} per pod")

# %% [markdown]
# ## Exercise 5.3 — how late is the first extra replica?
#
# A burst starts at $t$ = 0 and pushes `vllm:num_requests_waiting` far above the target. Predict the
# **worst-case** time until a new vLLM pod gets traffic. The table gives the chain of steps in
# sequence, and the source of each number:
#
# | step | worst case | source |
# |---|---|---|
# | GMP scrapes the pod | one full scrape interval (the burst lands just after a scrape) | `podmonitoring-vllm.yaml` |
# | the sample reaches the HPA through Cloud Monitoring and the adapter | `ADAPTER_LAG_S` | assumption (verify) |
# | the HPA controller's next sync | one full sync period, 15 s | kube-controller-manager default |
# | GKE provisions a new L4 Spot node, and the node joins | `NODE_S` | assumption (verify). It is possible that you cannot get Spot at all. |
# | the node pulls the vLLM image | `PULL_S` | assumption (verify). Image streaming makes the pull shorter. |
# | weights download + load, until `/health` answers | `LOAD_S` | assumption (verify) |
# | the readiness probe sees the answer | one full probe period | `vllm.yaml` |
#
# The scale-up policy (1 pod per 60 s) does not delay the *first* pod. Write `worst_case_s()`. It
# reads the two intervals from the files and returns seconds.

# %%
ADAPTER_LAG_S = 60      # Cloud Monitoring ingestion + adapter read (assumption, verify)
NODE_S = 120            # L4 Spot VM create + GKE node registration (assumption, verify)
PULL_S = 150            # vllm/vllm-openai is several GB (assumption, verify)
LOAD_S = 60             # Qwen2.5-1.5B: ~3 GB of weights from Hugging Face + load (assumption, verify)
podmon = yaml.safe_load((DEPLOY / "gke/podmonitoring-vllm.yaml").read_text())
vllm_dep = next(yaml.safe_load_all((DEPLOY / "gke/vllm.yaml").read_text()))

# %% exercise
def worst_case_s() -> float:
    ### BEGIN SOLUTION
    scrape = float(podmon["spec"]["endpoints"][0]["interval"].rstrip("s"))
    probe = vllm_dep["spec"]["template"]["spec"]["containers"][0]["readinessProbe"]["periodSeconds"]
    return scrape + ADAPTER_LAG_S + 15 + NODE_S + PULL_S + LOAD_S + probe
    ### END SOLUTION

# %% check
assert worst_case_s() == 15 + 60 + 15 + 120 + 150 + 60 + 5, worst_case_s()
detect = 15 + ADAPTER_LAG_S + 15
print(f"✅ ~{worst_case_s() / 60:.1f} min worst case (assumptions); only {detect} s of it is detection — "
      f"the rest is capacity arriving, so the queue built meanwhile is what minReplicas, a warm node or "
      f"faster cold starts (image streaming, cached weights: layer 03) must absorb")

# %% [markdown]
# ## Exercise 5.4 — what an hour of the lab costs
#
# Write `lab_cost(hours, gpu_nodes, prices)`. It returns the cost in dollars for `hours` of these
# items:
#
# - `gpu_nodes` L4 Spot VMs,
# - one system VM,
# - the forwarding rule of the regional load balancer,
# - the cluster management fee minus the free-tier credit. The credit covers one zonal cluster, so the
#   net fee is 0 here.
#
# The prices in the next cell are **assumptions to verify** (us-central1, Sep 2026). They are not
# quotes. Refer to `COMPUTE.md` at the repo root. On 2026-12-27, `g2-standard-4` in us-central1 was
# \$0.71/h on demand and \$0.42/h as Spot (verify). At these two prices, an hour with one node is ≈ \$0.58,
# not \$0.44.

# %% exercise
PRICES = {                         # USD per hour — VERIFY before relying on them
    "g2-standard-4": 0.70,         # on-demand, ~Sep 2026 (verify); 0.71 on 2026-12-27
    "spot_discount": 0.60,         # assumed; 60-91% in Sep 2026, 41% on 2026-12-27 (verify)
    "e2-standard-4": 0.134,        # system node (verify)
    "lb_forwarding_rule": 0.025,   # regional external ALB, first rule (verify)
    "cluster_fee": 0.10,           # GKE management fee (verify)
    "cluster_fee_credit": 0.10,    # free tier: one zonal/Autopilot cluster per billing account (verify)
}

def lab_cost(hours: float, gpu_nodes: int, prices: dict = PRICES) -> float:
    ### BEGIN SOLUTION
    gpu = gpu_nodes * prices["g2-standard-4"] * (1 - prices["spot_discount"])
    per_hour = gpu + prices["e2-standard-4"] + prices["lb_forwarding_rule"] + max(0.0, prices["cluster_fee"] - prices["cluster_fee_credit"])
    return round(hours * per_hour, 4)
    ### END SOLUTION

# %% check
assert lab_cost(1, 1) == round(0.28 + 0.134 + 0.025, 4) == 0.439
assert lab_cost(2, 2) == round(2 * (0.56 + 0.134 + 0.025), 4)
assert lab_cost(1, 0) == 0.159                           # GPU pool at zero: you still pay for the rest
print(f"✅ installed, busy or idle: ≈ ${lab_cost(1, 1):.2f}/h with its one L4 Spot node (assumed prices); "
      f"uninstalled but not destroyed, a forgotten day still costs up to ≈ ${lab_cost(24, 0):.2f}")

# %% [markdown]
# Keep the three states separate.
#
# **Installed and idle**: `lab_cost(1, 1)` ≈ \$0.44/h. This cost occurs because the
# `minReplicas: 1` of the HPA keeps one vLLM pod in operation, and thus one L4 Spot node. The GPU pool
# never gets to 0 while the workloads exist. To bring the pool to 0 with the workloads in place, you
# need scale-to-zero: KEDA, or an HPA with `minReplicas: 0`. The HPA needs the `HPAScaleToZero` gate, which
# is beta and on by default from Kubernetes 1.37 (verify).
#
# **After `uninstall.sh`**: the pool drains to 0, and at most `lab_cost(1, 0)` ≈ \$0.16/h stays. This cost
# is for the system node and disks (~\$0.13/h plus disks). It also includes the forwarding rule of the
# load balancer, but only while a Gateway still exists. `uninstall.sh` deletes the Gateway.
# `lab_cost` counts the rule anyway, as an upper limit.
#
# **After `terraform destroy`**: \$0.
# That last step is the step that people forget.
#
# ## The plan
#
# The next cell runs `deploy/gke/install.sh` in dry-run mode. The exact sequence is important:
#
# - the CRDs before the chart that creates objects of those kinds,
# - the InferencePool (Helm) before the HTTPRoute that refers to it,
# - the metrics adapter before the HPA that needs its API.

# %%
env = {"DRY_RUN": "1", "PROJECT_ID": "my-project", "PATH": "/usr/bin:/bin"}
out = subprocess.run(["bash", str(DEPLOY / "gke/install.sh")], env=env, capture_output=True, text=True, check=True).stdout
print("\n".join(l for l in out.splitlines() if l.startswith(("==>", "+ "))))

# %% [markdown]
# ## If you have deployed it
#
# If you set `IGW_GKE=1` and `kubectl` points at the cluster, this cell prints the read-only status.
# If not, it prints what to run.

# %%
if os.environ.get("IGW_GKE") == "1" and shutil.which("kubectl"):
    for cmd in (["kubectl", "get", "inferencepools,inferenceobjectives,gateways,httproutes"],
                ["kubectl", "get", "hpa", "vllm-qwen"], ["kubectl", "get", "pods", "-l", "app=vllm-qwen", "-o", "wide"]):
        print("$", " ".join(cmd))
        print(subprocess.run(cmd, capture_output=True, text=True).stdout or "(no output)")
else:
    print("offline: to deploy, run (see deploy/gcp/terraform/README.md and deploy/gke/README.md)")
    print("  cd deploy/gcp/terraform && cp terraform.tfvars.example terraform.tfvars && terraform init && terraform apply")
    print("  PROJECT_ID=<id> ZONE=us-central1-a deploy/gke/install.sh")
    print("then re-run this notebook with IGW_GKE=1 for live status, and tear down with "
          "PROJECT_ID=<id> deploy/gke/uninstall.sh + terraform destroy")

# %% [markdown]
# ## In a design review
#
# **Two-minute walkthrough.** "On GKE, we use Gateway mode. Terraform creates a zonal Standard cluster
# with the Gateway API and Managed Prometheus on. It also creates a proxy-only subnet for the regional
# load balancer. It also creates an L4 Spot pool that scales from zero. vLLM runs one replica per L4.
#
# "The llm-d router chart installs the endpoint picker with the same scorer config that we adjusted
# locally. The chart also installs the InferencePool that selects the vLLM pods, and our three
# InferenceObjectives. A Gateway of class `gke-l7-regional-external-managed` has an HTTPRoute to the
# InferencePool. This Gateway and its route make the load balancer ask the EPP for a pod on each
# request.
#
# "Managed Prometheus scrapes vLLM. The custom-metrics adapter gives `vllm:num_requests_waiting` and
# `vllm:num_requests_running` to the HPA. The queue is for bursts. The occupied batch slots are there
# so that the HPA does not remove capacity when the queue drains. The HPA adds at most one replica a
# minute. Because a Spot node, the image and the weights come first, the first extra replica still
# arrives minutes after a burst.
#
# "With one replica always up, an idle hour costs about $0.44 (one L4 Spot node plus the constant parts).
# Only an uninstall of the workloads brings the GPU pool to zero, and only `terraform destroy` stops
# the rest."
#
# **Drill questions**
#
# 1. *Why a proxy-only subnet?* Regional (and internal) Application Load Balancers run managed Envoy
#    proxies in your VPC. They need their own subnet with purpose `REGIONAL_MANAGED_PROXY`.
# 2. *What breaks if the HTTPRoute points at a Service instead of the InferencePool?* The load balancer
#    balances by its own policy and never calls the EPP. Thus there is no prefix affinity, no queue
#    awareness, and no objectives or shedding.
# 3. *The EPP pod crashes. What occurs to traffic?* It depends on the `failureMode` of the pool.
#    `FailClose` fails requests until an EPP is back (safe but unavailable). `FailOpen` routes the
#    requests with no scores. Run 2+ EPP replicas. By default, the chart makes them active-passive with
#    leader election.
