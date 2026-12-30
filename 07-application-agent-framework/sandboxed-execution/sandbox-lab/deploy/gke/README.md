# deploy/gke — the sandbox platform on GKE Sandbox, and one execution under gVisor

**What it does.** `apply.sh` does these steps:

1. It points kubectl at the cluster from [`../gcp/terraform`](../gcp/terraform/).
2. It makes sure that RuntimeClass `gvisor` exists (GKE creates it with the sandbox pool).
3. It changes the image paths to your Artifact Registry repository.
4. It applies the same generated objects as kind, with `runtimeClassName: gvisor` in each sandbox pod.
   These objects are:
   - the restricted namespaces,
   - the identities,
   - the quota,
   - the default-deny NetworkPolicies,
   - the egress proxy and stand-in upstream,
   - the admission policies,
   - the wrapper.
5. It creates the credential Secrets from a random value.
6. It runs one execution as a Job.

With `WITH_AGENT_SANDBOX=1`, it also installs the agent-sandbox controller (v1.0.2, verify) and a
`SandboxWarmPool` (`optional/`).

**Cost.** The first execution scales the gVisor pool from zero to one Spot `e2-standard-2` node. You pay
for that node while it runs (verify price). The autoscaler removes the node after it stays empty for
some time (about ten minutes by default, verify). The other costs are those of the cluster in
[`../gcp/README.md`](../gcp/README.md).

**Clean up.** `kubectl delete ns sandbox sandbox-egress sandbox-upstream sandbox-control` removes the
platform. `terraform -chdir=deploy/gcp/terraform destroy` removes the cluster.

## Run it

```bash
DRY_RUN=1 deploy/gke/apply.sh          # read the procedure
deploy/gke/apply.sh                    # values from `terraform output`; or PROJECT_ID=... ZONE=... CLUSTER=... REPO=...
kubectl -n sandbox logs job/run-example-0001
kubectl -n sandbox-egress logs deploy/egress-proxy     # the egress audit trail, one JSON line per request
kubectl get runtimeclass gvisor -o yaml                 # what GKE created (compare reference/)
```

| Path | What it is |
|---|---|
| `00`-`60-*.yaml` | generated from `sandboxlab/k8s/policy.py` (GKE target), applied in order |
| `workloads/` | the example Job, the warm pool, and the two objects that must fail |
| `reference/runtimeclass-gvisor.yaml` | the expected content of the RuntimeClass of GKE (verify). `apply.sh` applies this file only if the RuntimeClass `gvisor` does not exist |
| `optional/agent-sandbox.yaml` | SandboxTemplate + SandboxWarmPool + SandboxClaim (kubernetes-sigs/agent-sandbox `v1beta1`) |

`kubectl apply -f deploy/gke/` (not recursive) applies only the numbered files. The image fields contain
`LOCATION-docker.pkg.dev/PROJECT_ID/sandbox/python:3.12-slim`. `apply.sh` replaces the repository part of this
path with your repository.

## Check of 2026-12-27

- **agent-sandbox.** The pin stays at v1.0.2. The current release is v1.0.15 (2026-12-17), with the same `v1beta1` API
  (verify).
- **The template sets the node selector and the toleration of the gVisor nodes.** From GKE 1.35.5 (verify), a cluster
  with the Agent Sandbox add-on has the policy `secure-sandbox-policy`. The policy refuses a `Sandbox` without these
  two fields. It reads the `Sandbox` before the RuntimeClass can add them to the pod (verify). The text of the policy
  is in agent-sandbox v1.0.15, `examples/policy/vap/`. `apply.sh` installs the open source controller and not this
  policy.
- **The policy on Google's pages.** The migration page and the install page (2026-12-16) give no first version for the
  policy. The policy of the add-on examines only `v1alpha1` resources. On GKE 1.36.3-gke.1767000 and later,
  `sandbox-core-policy` and `sandbox-hardening-policy` replace it. With the open source controller, you apply and own
  the policy, and the recommended policy permits only gVisor.
- **Tests.** The render check and the offline tests of the lab pass with this template. Nobody ran it on GKE on
  2026-12-27.
