# deploy/gke — an MoE with expert parallelism on two L4s in GKE (T3, optional)

**What it does:** this deploy serves Qwen1.5-MoE-A2.7B-Chat with vLLM. The model has 14.3 B parameters
and is 28.6 GB in bf16. 28.6 GB is more than one 24 GB L4 holds. vLLM runs on one `g2-standard-24` node
(2 × L4, PCIe, no NVLink) with `--tensor-parallel-size 2 --enable-expert-parallel` by default. Then the
deploy measures the serving performance of the model from a CPU Job with `vllm bench serve`.

`./run.sh layout` changes the layout between TP, TP+EP and DP+EP on the same node. These layouts give
the comparison of notebook 04 on managed hardware.

**No new Terraform.** The cluster comes from layer 02. The Terraform in
[`02-cuda-nccl-runtime/cuda-and-nccl/cuda-nccl-lab/deploy/gcp/terraform/`](../../../../../02-cuda-nccl-runtime/cuda-and-nccl/cuda-nccl-lab/deploy/gcp/terraform/)
creates a zonal GKE Standard cluster. The `l4x2` pool of this cluster is on by default, uses Spot, has
0 to 2 nodes and has a GKE-managed driver. This pool is exactly the node that these manifests select
(`cloud.google.com/gke-accelerator: nvidia-l4`, `node.kubernetes.io/instance-type: g2-standard-24`, a
toleration for the `nvidia.com/gpu` taint). The [README](../../../../../02-cuda-nccl-runtime/cuda-and-nccl/cuda-nccl-lab/deploy/gcp/README.md) of that Terraform deploy gives information about quota, prerequisites and cost.

| File | What it is |
|---|---|
| `00-namespace.yaml` | The namespace `moe-lab`. If you delete it, everything here is gone. |
| `01-vllm-moe-ep2.yaml` | A `Deployment` and a `Service` on port 8000. The `Deployment` has 2 GPUs = TP × DP, probes on `/health`, 8 GiB `/dev/shm` for NCCL and an HF cache. `--enable-return-routed-experts` is on, for notebook 02. |
| `02-bench-job.yaml` | A `Job` that runs `vllm bench serve` against the Service (random 256-in / 128-out prompts, `--ignore-eos`). It has no GPU. Thus it runs on the system pool. |
| `run.sh` | The subcommands `status`, `up`, `layout tp\|tp_ep\|dp_ep`, `bench [CONCURRENCY]`, `logs` and `clean`. `DRY_RUN=1` prints the kubectl commands. |

```bash
cd ../../../../../02-cuda-nccl-runtime/cuda-and-nccl/cuda-nccl-lab/deploy/gcp/terraform
terraform apply                                   # once; see its README (enable_multi_gpu_pool = true is the default)
$(terraform output -raw get_credentials)
cd -                                              # back here
./run.sh up                                       # 10-30 min the first time: Spot node from zero, image, 28.6 GB of weights
./run.sh bench 1 && ./run.sh bench 16             # -> out/bench_tp_ep_c1.txt, out/bench_tp_ep_c16.txt
./run.sh layout tp && ./run.sh bench 16           # the same model with every expert split in half
./run.sh layout dp_ep && ./run.sh bench 16        # data-parallel attention, experts split whole
python -m moelab bench-parse out/bench_tp_c16.txt
```

To read the router from inside the cluster, run `kubectl -n moe-lab port-forward svc/vllm-moe 8000:8000`.
Then run notebook 02 with `MOELAB_URL=http://127.0.0.1:8000`. The notebook finds the 60 experts, top-4,
of Qwen1.5-MoE-A2.7B in `moelab.configs` by the served model id.

**What to look for.** `./run.sh logs` shows the memory that each GPU loaded and the KV cache that each GPU
got. It also shows the warning *"Using default MoE config. Performance might be sub-optimal!"* This message tells
you that vLLM has no tuned fused-MoE config for this model on the L4 (notebook 05).

Between layouts, compare two values. The first value is the mean ITL at concurrency 1, because EP does
not divide the experts of a token equally between the GPUs. The second value is the output tokens per
second at concurrency 16. Notebook 04 predicts both.

**Driver.** The `vllm/vllm-openai:v0.30.0` image is a CUDA 13 build. An NVIDIA driver from the 580
series (verify) is necessary for this build.

The pools of layer 02 install the `DEFAULT` driver of GKE. If the pod fails with a CUDA driver/runtime
mismatch, set `gpu_driver_version = "LATEST"` in the `terraform.tfvars` of that lab. Then run
`terraform apply` again. New nodes get the newer driver.

**Checked 2026-12-27 (verify).** The image stays at vLLM v0.30.0. The current release is v0.36.0. From v0.35.0, the
default all-to-all backend, `auto`, is `allgather_reducescatter` on the L4. Thus the three layouts stay the same. The Terraform of
layer 02 is valid with the google provider 8.12.0, with one deprecation warning (`remove_default_node_pool`).

Nobody ran this path on a cluster on that date.

## Cost and cleanup

The 2 × L4 node exists only while the vLLM pod exists. On 2026-12-27 in us-central1, a
`g2-standard-24` costs \$1.20 per hour on Spot and \$2.00 on demand (verify). The Spot price depends on
the region and can change each day. [`COMPUTE.md`](../../../../../COMPUTE.md) has the dated prices.

To this cost, add the system node and the management fee of the cluster. An hour of
experiments costs a few dollars. The benchmark Job uses the system pool.

```bash
./run.sh clean                                    # delete the namespace; the l4x2 node scales to zero (~10 min)
terraform -chdir=../../../../../02-cuda-nccl-runtime/cuda-and-nccl/cuda-nccl-lab/deploy/gcp/terraform destroy
```

Sometimes Spot capacity is not available. Google Cloud can also reclaim a Spot node with a ~30 s warning. If Google Cloud reclaims the node, the pod
restarts and downloads the weights again (the cache is node-local). For a more stable demo, create the
pool without Spot (`gpu_spot = false` in the tfvars of layer 02).
