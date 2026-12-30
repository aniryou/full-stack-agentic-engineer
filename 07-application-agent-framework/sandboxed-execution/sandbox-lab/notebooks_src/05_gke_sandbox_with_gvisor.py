# %% [markdown]
# # 05 · GKE Sandbox with gVisor: the same pods, on a real kernel boundary
#
# **Tier:** T3 to run (a GKE cluster from `deploy/gcp/terraform`), but everything here is **T0**. The
# notebook reads the Terraform as text and validates the manifests against Kubernetes 1.34. It answers the
# design-review checklist offline, and it calculates the cost and the size of the pool. To deploy the lab on
# GKE, use `deploy/gcp/terraform` + `deploy/gke/apply.sh`.
#
# ![The enforcement points on Kubernetes: the Job or the warm pool creates the Pod, admission examines it, and the NetworkPolicy leaves only the proxy open.](https://raw.githubusercontent.com/aniryou/full-stack-agentic-engineer/main/07-application-agent-framework/sandboxed-execution/figures/k8s-enforcement-points.svg)
#
# *Figure from the sandboxed execution primer, §5 Sandboxes on Kubernetes: see the sandbox node. GKE makes the RuntimeClass `gvisor` itself, and the Pod selects it with `runtimeClassName gvisor`.*
#
# ## The one-minute version
#
# On GKE, the rungs of the isolation ladder above a container are a *node-pool setting*, not code (PRIMER §5, §9). A node pool
# with `sandbox_config { type = "GVISOR" }` runs every pod that names `runtimeClassName: gvisor`. These pods
# run under the user-space kernel of gVisor, on nodes that no other workload goes to. The design decisions
# are:
#
# * **A second, dedicated pool**: GKE Sandbox needs it, because GKE Sandbox cannot use the first pool. GKE itself
#   puts the taints and labels on the sandbox nodes, and it creates the `gvisor` RuntimeClass.
# * **The sandbox type is a choice**: from provider 8.8.0 (2026-10-21), the field also accepts `MICROVM`, a VM with its
#   own guest kernel for each pod. This type is GA from GKE 1.37.0-gke.4713000 (GKE release notes, 2026-10-07).
#   This lab uses `GVISOR`.
# * **No route to the internet**: private nodes and no Cloud NAT. The only destinations are Google APIs over
#   Private Google Access. Thus images come from Artifact Registry.
# * **The credential defence is not NetworkPolicy**: a NetworkPolicy cannot block the node-local metadata
#   server. `GKE_METADATA` mode, `automountServiceAccountToken: false` and a KSA with no IAM binding keep
#   cloud credentials away from the sandbox.
# * **Spot, autoscaling from zero**: the pool costs nothing when it is idle. The first execution scales it
#   up (minutes, not seconds).
#
# The same manifests that you validated on kind (notebook 02) run here, with `runtimeClassName: gvisor`.

# %%
import json
from sandboxlab import bench, gke
from sandboxlab.k8s import manifests as m, policy as P, render

for c in gke.review():
    print(f"{'OK ' if c.ok else 'MISS'}  {c.name:<40} {c.evidence}")

# %% [markdown]
# ## Worked example: the GKE sandbox pod differs from the kind one in one field
#
# The policy renders the same objects for the two targets. The `runtimeClassName` of the sandbox pod is
# `gvisor` on GKE and `sandbox-runc` on kind, and the image comes from Artifact Registry. Everything else is
# identical: the securityContext, no token, DNS off and sized volumes.

# %%
gke_pol, kind_pol = P.SandboxPolicy.gke(), P.SandboxPolicy.kind()
g = P.run_code_job(gke_pol, "print(1)", "x")["spec"]["template"]["spec"]
k = P.run_code_job(kind_pol, "print(1)", "x")["spec"]["template"]["spec"]
print("GKE  runtimeClassName:", g["runtimeClassName"], "| image:", g["containers"][0]["image"])
print("kind runtimeClassName:", k["runtimeClassName"], "| image:", k["containers"][0]["image"])
same = {kk: g[kk] for kk in ("automountServiceAccountToken", "dnsPolicy", "securityContext")}
print("identical on both:", json.dumps(same, default=str))

# %% [markdown]
# ## Worked example: cold start by isolation level
#
# gVisor adds to the start time of a container. A Kubernetes cold start also adds the API, the scheduler and
# the node scale-up. A warm pool removes that time, at the cost of idle capacity. The rows that this machine
# can measure say "measured". The other rows are sample output in the documented format (illustrative).

# %%
for row in bench.ladder(bench.measure(["fork_exec", "process"], n=5)):
    print(row.row())

# %% [markdown]
# ## Exercise 5.1 — the Terraform keeps the sandbox contract
#
# `gke.review()` reads `deploy/gcp/terraform/*.tf` and answers the review questions. Return the set of check
# names that pass. The design depends on these checks: gVisor, no NAT by default, Dataplane V2
# (NetworkPolicy enforced) and the GKE metadata server. Assert that the set contains them.

# %% exercise
def passing_checks() -> set:
    ### BEGIN SOLUTION
    return {c.name for c in gke.review() if c.ok}
    ### END SOLUTION

# %% check
ok = passing_checks()
for needed in ("sandbox pool runs gVisor", "no Cloud NAT by default", "NetworkPolicy enforced",
               "Workload Identity / GKE metadata server", "sandbox pool scales from zero"):
    assert needed in ok, needed
print("✅ the Terraform passes every load-bearing check:")
for n in sorted(ok):
    print("   -", n)

# %% [markdown]
# ## Exercise 5.2 — predict what `terraform validate` says (a case-sensitive pitfall)
#
# One product has three spellings:
#
# - `gcloud container node-pools create --sandbox type=gvisor`,
# - `runtimeClassName: gvisor` in a pod,
# - the Terraform field `node_config.sandbox_config.type`.
#
# The google provider (8.4.0) examines that field with
# `validation.StringInSlice([]string{"GVISOR"}, false)`. The `false` is `ignoreCase`. From 8.8.0, the provider also accepts
# `MICROVM` (verify). That value is not one of the candidates here.
#
# **Predict** for each
# candidate value if `terraform validate` accepts it. Then write `sandbox_types_in(tf_text)`. It returns
# every value that a `sandbox_config { … }` block sets for `type`. Thus a review can examine the real file,
# and not trust a comment.

# %% exercise
import re

accepted = {"GVISOR": None, "gvisor": None, "gVisor": None, "runsc": None}
### BEGIN SOLUTION
accepted = {"GVISOR": True, "gvisor": False, "gVisor": False, "runsc": False}
### END SOLUTION


def sandbox_types_in(tf_text: str) -> list:
    ### BEGIN SOLUTION
    return re.findall(r'sandbox_config\s*\{[^}]*?\btype\s*=\s*"([^"]*)"', tf_text)
    ### END SOLUTION

# %% check
import hashlib
assert None not in accepted.values(), "predict every spelling"
assert hashlib.sha256(repr(sorted(accepted.items())).encode()).hexdigest()[:12] == "6e1c6426b924", (
    "not quite: StringInSlice with ignoreCase=false accepts exactly the listed string, nothing else")
assert sandbox_types_in('sandbox_config {\n  type = "gvisor"\n}\n') == ["gvisor"]
assert sandbox_types_in('guest_accelerator {\n  type = "nvidia-l4"\n}\n') == []   # another block's `type`
found = sandbox_types_in((render.LAB_ROOT / "deploy/gcp/terraform/node_pools.tf").read_text())
assert found and all(accepted.get(v) for v in found), found
print(f'✅ node_pools.tf sets sandbox_config.type = {found} — the only spelling the provider accepts')
print("   (gcloud's --sandbox type=gvisor and the pod's runtimeClassName: gvisor are lower-case)")

# %% [markdown]
# ## Exercise 5.3 — the metadata server is not a NetworkPolicy problem
#
# A frequent error is to "block the metadata server with a NetworkPolicy". You cannot do this, because a
# NetworkPolicy always permits traffic to the node. The defence is the GKE metadata server (`GKE_METADATA`),
# no mounted token and a service account with no roles. Make sure of these three things:
#
# - the sandbox pod sets `automountServiceAccountToken: false`,
# - the sandbox pod uses the `sandbox-exec` service account,
# - the node pools set `GKE_METADATA`.

# %% exercise
def metadata_defences() -> dict:
    tf = (render.LAB_ROOT / "deploy/gcp/terraform/node_pools.tf").read_text()
    ### BEGIN SOLUTION
    return {"no_token": g["automountServiceAccountToken"] is False,
            "unprivileged_sa": g["serviceAccountName"] == "sandbox-exec",
            "gke_metadata": 'mode = "GKE_METADATA"' in tf}
    ### END SOLUTION

# %% check
d = metadata_defences()
assert d == {"no_token": True, "unprivileged_sa": True, "gke_metadata": True}
# and RBAC gives sandbox-exec no permissions at all:
rbac = m.load_all(render.LAB_ROOT / "deploy/gke/10-rbac.yaml")
sa = [o for o in rbac if o["kind"] == "ServiceAccount" and o["metadata"]["name"] == "sandbox-exec"][0]
assert sa["automountServiceAccountToken"] is False
assert not any(o["kind"] == "RoleBinding" and any(s["name"] == "sandbox-exec" for s in o["subjects"]) for o in rbac)
print("✅ no token, an unbound service account, and GKE_METADATA mode — not a NetworkPolicy")

# %% [markdown]
# ## Exercise 5.4 — size the pool and the cost per execution
#
# The inputs are a peak of 5 `run_code`/s, 2 s executions and a 45 s gVisor-pod cold start. The warm pool
# of the lab is **replace-after-use**. The runner deletes each pod after one execution, and the Deployment starts a
# replacement and makes it warm. Thus every execution holds a slot for 2 s of work *and* 45 s of warm-up.
#
# Return these three values:
#
# - the Little's-law mean occupancy (the floor),
# - the Erlang C slot count that keeps at most 20% of requests in a wait for a warm pod
#   (`bench.replace_after_use_slots`),
# - the cost of one execution.
#
# The cost is the share of a sandbox pod in an `e2-standard-2`, held for the run and for the warm-up of its
# replacement. Use a Spot price that you look up (mark it verify). See `COMPUTE.md` for prices.

# %% exercise
def pool_and_cost(rate: float, exec_s: float, cold_s: float, node_usd_per_hour: float) -> tuple:
    """Return (mean_occupancy, slots, cost_per_execution_usd) for pods sharing an e2-standard-2 (2 vCPU, 8 GiB)."""
    ### BEGIN SOLUTION
    mean = bench.littles_law_pool(rate, exec_s, cold_s)["total_ceil"]
    slots = bench.replace_after_use_slots(rate, exec_s, cold_s, 0.2)
    fits = gke.pods_per_node(2, 8, 0.5, 0.3125)      # 500m CPU, 320Mi per sandbox pod, after reservations
    cost = gke.cost_per_execution_usd(exec_s + cold_s, node_usd_per_hour, fits)   # run + the replacement's warm-up
    return mean, slots, cost
    ### END SOLUTION

# %% check
mean, slots, cost = pool_and_cost(5, 2, 45, node_usd_per_hour=0.02)   # ~$0.02/h for a Spot e2-standard-2 (VERIFY)
assert mean == bench.littles_law_pool(5, 2, 45)["total_ceil"] == 235   # 10 busy + 225 warming, on average
assert slots == bench.servers_for(5, 47, max_p_wait=0.2) and slots > mean
fits = gke.pods_per_node(2, 8, 0.5, 0.3125)
assert abs(cost - gke.cost_per_execution_usd(47, 0.02, fits)) < 1e-12, "a one-shot pod pays its warm-up too"
reuse = bench.servers_for(5, 2, max_p_wait=0.2)
print(f"✅ replace-after-use: {mean} slots on average, {slots} for P(wait) <= 0.2 — a 45 s cold start dominates")
print(f"   cost per execution ~ ${cost:.6f} at $0.02/h per node (VERIFY the price; see COMPUTE.md), 47 of it warm-up")
print(f"   a reuse pool ({reuse} slots) or a snapshot restore cuts that — reuse carries state between executions,")
print("   and one snapshot must never be restored into two tenants (PRIMER §2, §6)")

# %% [markdown]
# ## Deploying it (T3)
#
# ```bash
# cd deploy/gcp/terraform && cp terraform.tfvars.example terraform.tfvars   # set project_id
# terraform init && terraform apply                 # ~10 min: 2 pools, GVISOR, no NAT
# cd ../../.. && deploy/gcp/mirror-image.sh          # python:3.12-slim -> Artifact Registry
# deploy/gke/apply.sh                                # the platform + one execution under gVisor
# python3 -m sandboxlab gke-review                   # this checklist, on your .tf files
# ```
#
# To clean up, run `terraform -chdir=deploy/gcp/terraform destroy`. For the cost and the cleanup, see
# [`deploy/gcp/README.md`](../deploy/gcp/README.md).

# %% [markdown]
# ## In a design review
#
# **Two minutes.** "On GKE, the kernel isolation is a node-pool setting: a second pool with
# `sandbox_config { type = \"GVISOR\" }`. Every pod with `runtimeClassName: gvisor` runs on that pool under
# a user-space kernel, on nodes that nothing else touches. GKE puts the taints and labels on those nodes and
# creates the RuntimeClass. Thus a pod needs only the class name.
#
# "I make the cluster private with no Cloud NAT. Thus nothing has a route to the internet, and images come
# from Artifact Registry over Private Google Access. Private Google Access is still a path to Google APIs,
# thus the default-deny NetworkPolicy of the sandbox closes that path too. The egress proxy reaches only in-cluster
# upstreams, unless I turn NAT on intentionally. Even then, NetworkPolicy on Dataplane V2 keeps the
# sandboxes off the internet. gVisor is a kernel boundary, not a network boundary.
#
# "The one thing that a NetworkPolicy cannot do is to block the node-local metadata server. Thus the
# cloud-credential defence is `GKE_METADATA` mode, no mounted token and a KSA with no IAM binding.
#
# "The pool is Spot and scales from zero, thus it costs nothing when it is idle. But the first execution
# has a 40-to-50-second cold start. That is why interactive traffic gets a warm pool. The
# manifests are the ones that I validated on kind, with one field changed."
#
# **Drill 1.** *`terraform validate` fails on the sandbox pool. The value looks correct.* Provider
# 8.4.0 validates `sandbox_config.type` against exactly `"GVISOR"`. From 8.8.0, `"MICROVM"` is a second valid value
# (verify). `"gvisor"` fails in 8.4.0, but it is the value that `gcloud` accepts. This lowercase value is the most frequent typo in a GKE Sandbox module.
#
# **Drill 2.** *We added a NetworkPolicy to block 169.254.169.254, and the pod still reached it.*
# NetworkPolicy never blocks traffic to the node of the pod itself, and the metadata server is node-local.
# Use Workload Identity: with `GKE_METADATA` on the pool, the pods get the identity of their KSA. If that
# KSA has no IAM roles, there is nothing to steal. As a second layer, set
# `automountServiceAccountToken: false`, thus there is also no Kubernetes token.
#
# **Drill 3.** *The first execution took 45 seconds: is gVisor that slow?* No, gVisor adds tens to hundreds
# of milliseconds. The 45 seconds is the time that Kubernetes takes to scale the Spot pool from zero: VM
# boot, image pull and node registration. Keep a warm pool (or snapshot/restore) for interactive work. Let
# the pool scale to zero only for bursty or batch traffic, where a cold start is acceptable.
