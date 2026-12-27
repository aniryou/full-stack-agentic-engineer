# deploy/gcp — a GKE Sandbox (gVisor) cluster with no route to the internet

**What it does.** `terraform/` creates these resources:

- a zonal GKE Standard cluster with private nodes and Dataplane V2 (NetworkPolicy enforced), Workload
  Identity and Managed Prometheus,
- a one-node `e2-standard-2` system pool for the proxy and the stand-in upstream,
- a **GKE Sandbox node pool** (`sandbox_config { type = "GVISOR" }`, COS with containerd, Spot,
  autoscaling from 0 to 3, `podPidsLimit` 128, GKE metadata server),
- a least-privilege node service account,
- an Artifact Registry repository for the sandbox image,
- a Cloud Router and Cloud NAT, only with `enable_nat = true`.

`mirror-image.sh` copies `python:3.12-slim` into that repository, because private nodes cannot reach
Docker Hub. Then [`../gke/apply.sh`](../gke/) installs the sandbox platform.

**Cost.** You pay for what you use. Prices change. Find them for your region and mark them (verify):

- The `e2-standard-2` of the system pool runs while the cluster exists (approximately $0.07/h on
  demand in us-central1, verify).
- The free tier covers the GKE management fee for one zonal cluster per billing account (verify).
- The gVisor pool costs nothing at zero nodes. While executions run, it costs a Spot `e2-standard-2`
  per node. Spot is less than on-demand, and the discount
  depends on the region and the date (60-91 % in September 2026, verify).
- GKE Sandbox has no surcharge of its own (verify).
- Artifact Registry storage for one ~50 MB image and Managed Prometheus ingestion are cents per month
  at lab volume (verify).

If you turn on Cloud NAT, it has a charge per hour and per GB. See [`COMPUTE.md`](../../../../../COMPUTE.md).

**Clean up.** `terraform -chdir=deploy/gcp/terraform destroy` removes everything that this directory
created (`deletion_protection` is off by default). The images in Artifact Registry go with the
repository.

## Run it

```bash
cd deploy/gcp/terraform
cp terraform.tfvars.example terraform.tfvars      # set project_id (and authorized_networks to your IP/32)
terraform init && terraform plan                  # read the plan: 2 pools, no NAT, GVISOR
terraform apply                                   # ~10 minutes
cd ../../.. && deploy/gcp/mirror-image.sh         # python:3.12-slim -> Artifact Registry
deploy/gke/apply.sh                               # the sandbox platform + one execution under gVisor
python3 -m sandboxlab gke-review                  # the design-review checklist, read from these .tf files
```

To see the `gcloud` equivalent of the cluster and the pool, run
`python3 -c "from sandboxlab import gke; print(gke.GCLOUD_EQUIVALENT)"`.

## Design notes

* **`type = "GVISOR"`**: the provider validates the value, and the comparison is case-sensitive. The
  `gcloud` flag is lowercase (`--sandbox type=gvisor`). GKE Sandbox needs a second node pool. The first
  pool cannot be a GKE Sandbox pool. GKE itself adds the node label and taint
  `sandbox.gke.io/runtime=gvisor` and creates RuntimeClass `gvisor` (verify). Thus this directory
  declares no taint, and pods need only `runtimeClassName: gvisor`.
* **No internet egress by default**: the nodes are private and there is no NAT. The only destinations
  are Google APIs over Private Google Access (verify that it covers `*.pkg.dev` for your setup). Those
  APIs are still a way out, because the bucket of an attacker is a Google API. Thus the default-deny
  NetworkPolicy of the sandbox namespace (or VPC Service Controls) is the control that closes them. With
  `enable_nat = true`, the full subnet gets a route out, and after that only NetworkPolicy (Dataplane
  V2) keeps sandboxes off the internet. The gVisor runtime does not keep sandboxes off the
  internet, because its default `--network=sandbox` gives the workload a full userspace network stack.
* **Metadata server**: a NetworkPolicy cannot block the node-local metadata path (verify). The
  protection is `GKE_METADATA` mode, `automountServiceAccountToken: false` and a KSA with no IAM binding.
* **Agent Sandbox add-on**: `enable_agent_sandbox_addon` turns on the managed
  kubernetes-sigs/agent-sandbox of GKE (verify availability). `WITH_AGENT_SANDBOX=1 ../gke/apply.sh`
  installs the upstream controller instead. Use the upstream controller: a search extract of the GKE
  documentation (2026-12-27) calls the add-on "legacy" and points to the open source release (verify).
  With the add-on, the `v1beta1` objects of the lab need GKE 1.36.3-gke.1767000 or later (search extract,
  verify).

## Check of 2026-12-27

* **Provider.** `terraform validate` accepts this configuration with the google provider 8.12.0 and Terraform
  1.17.3. It gives one deprecation warning, for `remove_default_node_pool` (deprecated from 8.9.0). From GKE
  1.36.4-gke.1469000, you can create a cluster with `initial_node_count = 0` instead. The code stays as it
  is. Nobody ran `terraform apply` on that date.
* **The sandbox type is a choice.** From provider 8.8.0 (2026-10-21), `sandbox_config.type` accepts `MICROVM`
  beside `GVISOR`. A search extract gives GA from GKE 1.37.0-gke.4713000, x86 nodes with nested
  virtualization, and no E2 machines. No other source confirms these facts (verify).
  This Terraform keeps `GVISOR` on `e2-standard-2`.
