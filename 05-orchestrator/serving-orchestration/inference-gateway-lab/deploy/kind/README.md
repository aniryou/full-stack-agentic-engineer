# deploy/kind — the real llm-d Router on a laptop (T0 + Docker, CPU only)

This is a kind cluster with one node. The cluster has these parts:

- The CRDs: `InferencePool` v1 (Gateway API Inference Extension v1.6.2) and `InferenceObjective`
  (llm-d-router v1.1.0). That CRD serves `v1` and the deprecated `v1alpha2`, which the chart still renders.
- Three `llm-d-inference-sim` pods (`sim-deployment.yaml`). They have the per-request latency formula and the
  prefix cache of the fake backend. But they do not put prefills in a queue behind each other (see
  `../local/README.md`).
- The **llm-d Router in standalone mode**, from the `llm-d-router-standalone` Helm chart (`router-values.yaml`).
  It contains the EPP with an Envoy sidecar that listens on :8081, and an `InferencePool`. The pool has the name of
  the release (`igw`) and selects `app: vllm-sim`. The Router also contains the objectives `premium` (100) and `batch` (−10).
  The EPP runs the lab preset `default-weighted` verbatim (`router.epp.pluginsCustomConfig`).

**Cost:** free (local CPU). **Cleanup:** run `./down.sh`.

```bash
./up.sh                                               # DRY_RUN=1 ./up.sh to see every command first
kubectl port-forward svc/igw-epp 8081:8081 &
ROUTER_URL=http://localhost:8081 ../local/smoke.sh    # x-inference-pod shows which simulator served
kubectl logs deploy/igw-epp -c epp | tail             # the EPP's own view (JSON logs)
./down.sh                                             # deletes the kind cluster
```

Requirements: Docker, `kind` (v0.30+), `kubectl` and `helm` (v3.14+ for OCI charts). The node image
`kindest/node:v1.34.0` of kind has the mark verify. `router-values.yaml` decreases the default EPP requests of the
chart (8 CPU, 8 GiB), so that the EPP fits on a laptop.

You can override the versions with environment variables: `GAIE_VERSION` (v1.6.2), `ROUTER_VERSION` (v1.1.0) and
`ROUTER_CHART_VERSION`. `ROUTER_CHART_VERSION` has the default `ROUTER_VERSION`. The guides of
llm-d v1.1.0 pin the same Router release. Use Router 1.0 or later: the config of the lab is `llm-d.ai/v1`, and
v0.10.0 does not read it. All of these versions have the mark (verify). Examine the release pages before you trust them.

**Checked on 2026-12-27:** the Router pin moved from v0.10.0 to v1.1.0. The offline checks of the lab pass (CRD
schemas, rendered manifests, the test suite). Nobody ran this kind path on a cluster on that date.

The simulator pin
stays at v0.11.2. The manifests and the CI of Router v1.1.0 use the simulator image v1.2.0 (verify). We found no
upstream test of simulator v0.11.2 with this Router. If a smoke test fails, change the image tag in
`sim-deployment.yaml` first.

**Optional: Gateway mode on kind.** Instead of the standalone chart, install a Gateway API
implementation that supports InferencePool. The llm-d guides document agentgateway and Istio (verify the current versions).
Then install the `llm-d-router-gateway` chart with `--set httpRoute.create=true`, and an HTTPRoute whose backendRef
is the InferencePool. `deploy/gke/gateway.yaml` shows the shapes of the objects. Replace the GatewayClass with the
GatewayClass of your implementation.
