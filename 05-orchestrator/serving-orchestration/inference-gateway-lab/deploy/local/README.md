# deploy/local — the stack in Docker Compose (T0 + Docker, CPU only)

This stack has three backends with the shape of vLLM, and the lab router in front of them. Prometheus scrapes the backends
and the router.

**Cost:** free (local CPU). **Cleanup:** run `./down.sh`.

| Profile | Backends | Needs |
|---|---|---|
| `sim` (default) | 3 × `ghcr.io/llm-d/llm-d-inference-sim:v0.11.2` (verify tag) | Docker, pull access to ghcr.io |
| `fake` | 3 × the bundled `igwlab.fakebackend` (built from this lab) | Docker only |

The two profiles use the same *per-request* latency model:

- TTFT = 2 ms + 50 µs × uncached prompt tokens.
- 4 ms for each output token.
- 8 batch slots.
- 2,048 × 16-token KV blocks with prefix caching.

`EngineProfile().sim_args()` generates the simulator flags, and `tests/test_manifests.py` keeps them in sync.

Under load, the two profiles are different. On a replica, the fake backend puts prefills in a queue behind each
other. The simulator runs each prefill independently. It only makes prefill and decode longer, by up to 1.14×, as
the batch fills (`--time-factor-under-load`). Thus cache-aware routing saves less TTFT on the `sim` profile. On
that profile, compare the hit rates and the per-endpoint split.

This stack has no GPU. For real vLLM, see [`../any-gpu`](../any-gpu/README.md).

```bash
./up.sh                    # PROFILE=fake ./up.sh for the bundled backend; DRY_RUN=1 prints the steps
./smoke.sh                 # 3 identical long-prefix requests: all land on the same backend
open http://localhost:9090 # Prometheus: try  sum by (endpoint) (igw_request_total)
./down.sh                  # remove containers, network and the locally built igwlab:local image
```

**Checked on 2026-12-27:** this stack does not use the llm-d Router image. The lab router in it follows the behavior of
llm-d Router v1.1.0 (v0.10.0 before that date). The offline checks of the lab pass. Nobody ran the containers on that
date. The simulator pin stays at v0.11.2. The manifests and the CI of Router v1.1.0 use the simulator image
v1.2.0 (verify).

The router listens on `http://localhost:9000` (`/v1/chat/completions`, `/metrics`, `/debug/state`).
It uses the `default-weighted` preset and two InferenceObjectives (`premium=100`, `batch=-10`). A request selects
its objective with the header `x-llm-d-inference-objective`. If the router runs, notebook 04 benchmarks it.
