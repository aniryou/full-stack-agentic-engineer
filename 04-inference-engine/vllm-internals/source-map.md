# vLLM source map

This file shows where each concept of [`vllm-internals-primer.md`](vllm-internals-primer.md) is in the vLLM source.
It also gives an order in which to read the source.

**State read.** The source is the repository `vllm-project/vllm`, branch `main`, commit `5840d95` (2026-09-25),
fetched 2026-09-26. The title of the commit is "[Bugfix][ROCm] AMD-Quark mixed-precision DeepSeek-V4.1 support
(#57071)". The latest PyPI release at that time was 0.30.0 (2026-09-22).

The line numbers in this file are for that commit. On `main`, they change each day. If a number is incorrect, search
for the name of the symbol. To browse the same tree, use this command:
`git clone --filter=blob:none https://github.com/vllm-project/vllm && git -C vllm checkout 5840d95`.

**Second check, 2026-12-27.** Read this commit, not `main`. `5840d95` is in v0.31.0 and in all later releases. From
v0.34.0 (November 2026), Model Runner V1 is gone. The 16-token block and the pool sizing of primer §4.7 are no longer
the default.

The second check compared the line numbers with the source again, and they are correct for `5840d95`. The last section
lists what moved by v0.36.0.

**Tier:** T0 (you only read the code).

---

## Concept → file → key symbols

| Concept (primer §) | File | Key classes / functions (line at `5840d95`) |
|---|---|---|
| CLI entry, API server launch (1.3) | `vllm/entrypoints/cli/serve.py` | `ServeSubcommand.cmd` (52): API-server count, headless, DP modes |
| | `vllm/entrypoints/launchers/api_server/entry.py` | `build_async_engine_client_from_engine_args` (67): builds `AsyncLLM` |
| Chat route and SSE (2.1) | `vllm/entrypoints/openai/chat_completion/api_router.py` | `create_chat_completion` (54) |
| | `vllm/entrypoints/openai/chat_completion/serving.py` | `OpenAIServingChat._create_chat_completion` (259), `chat_completion_stream_generator` (451) |
| Front-end engine (2.2) | `vllm/v1/engine/async_llm.py` | `AsyncLLM` (80), `add_request` (374), `generate` (666), `_run_output_handler` (793) |
| Request construction (2.2) | `vllm/v1/engine/input_processor.py` | `InputProcessor.process_inputs` (327) |
| Detokenize, stop strings (2.2) | `vllm/v1/engine/output_processor.py` | `OutputProcessor.process_outputs` (641) |
| | `vllm/v1/engine/detokenizer.py` | `BaseIncrementalDetokenizer.update` (96), `FastIncrementalDetokenizer` (166) |
| Messages (2.3) | `vllm/v1/engine/__init__.py` | `EngineCoreRequest` (109), `EngineCoreOutput`, `EngineCoreOutputs` (256), `FinishReason` |
| IPC client (1.3) | `vllm/v1/engine/core_client.py` | `EngineCoreClient.make_async_mp_client` (137), `AsyncMPClient` (1086), `InprocClient`, `DPLBAsyncMPClient` |
| Engine loop (1.3, 3.8) | `vllm/v1/engine/core.py` | `EngineCore` (111), `_initialize_kv_caches` (258), `step` (633), `step_with_batch_queue` (673), `preprocess_add_request` (1049), `EngineCoreProc` (1088), `run_busy_loop` (1473), `process_input_sockets` (1757), `process_output_sockets` (1859) |
| Request state (3.1) | `vllm/v1/request.py` | `Request` (60), `num_tokens_with_spec`, `update_block_hashes`, `__lt__`, `RequestStatus` (370) |
| Scheduler (3) | `vllm/v1/core/sched/scheduler.py` | `Scheduler.schedule` (557). In it: the RUNNING pass 624–857, the LoRA set 858–866, the WAITING pass 868–1344, and the code that builds `SchedulerOutput` at 1462. Also `_get_local_prefix_cache_hit` (524), `_preempt_request` (1539), `_update_after_schedule` (1584), `get_grammar_bitmask` (1943), `update_from_output` (1967), `_update_request_with_output` (2413), `_free_request` (2628) |
| | `vllm/v1/core/sched/async_scheduler.py` | `AsyncScheduler` (14), `_update_after_schedule` (25), `_update_request_with_output` (59) |
| | `vllm/v1/core/sched/output.py` | `NewRequestData`, `CachedRequestData`, `SchedulerOutput` (232), `GrammarOutput` |
| | `vllm/v1/core/sched/request_queue.py` | `FCFSRequestQueue`, `PriorityRequestQueue` (131) |
| | `vllm/v1/core/sched/utils.py` | `check_stop` (98) |
| Scheduler defaults (3.2) | `vllm/config/scheduler.py` | `SchedulerConfig`, `get_scheduler_cls`, `verify_max_model_len` |
| | `vllm/engine/arg_utils.py` | `EngineArgs.get_batch_defaults` (2823) |
| KV manager (4.4–4.5, 3.6) | `vllm/v1/core/kv_cache_manager.py` | `KVCacheManager.record_prefix_cache_stats` (253), `get_computed_blocks` (264), `allocate_slots` (371, full-sequence check 515–531), `free` (610) |
| Block pool, eviction (4.2, 4.6) | `vllm/v1/core/block_pool.py` | `BlockPool` (135), `get_new_blocks` (668), `touch` (754), `free_blocks` (776), `get_usage` (879), `BlockHashToBlockMap` |
| Blocks, free list, hashing, pool size (4.2–4.3, 4.7) | `vllm/v1/core/kv_cache_utils.py` | `KVCacheBlock` (177), `FreeKVCacheBlockQueue` (247), `generate_block_hash_extra_keys` (611), `hash_block_tokens` (650), `get_request_block_hasher` (827), `get_kv_cache_groups` (2286), `get_kv_cache_configs` (2650), `get_kv_cache_config_from_groups`, `update_kv_cache_capacity` |
| | `vllm/utils/hashing.py` | `sha256`, `get_hash_fn_by_name` |
| Per-type managers, hybrid (4.8), admission count (3.6) | `vllm/v1/core/single_type_kv_cache_manager.py` | `SingleTypeKVCacheManager.get_num_blocks_to_allocate` (180, evictable hits 255–265), `free` (578), `FullAttentionManager` (741, `find_longest_cache_hit` 745), `SlidingWindowManager` (948), `MambaManager` (1445) |
| | `vllm/v1/core/kv_cache_coordinator.py` | `UnitaryKVCacheCoordinator`, `HybridKVCacheCoordinator` (609), `get_kv_cache_coordinator` |
| KV specs, page size (4.7, 6.4) | `vllm/v1/kv_cache_interface.py` | `AttentionSpec` (483, `page_size_bytes`), `FullAttentionSpec`, `SlidingWindowSpec`, `MLAAttentionSpec`, `MambaSpec` |
| Memory profiling (4.7) | `vllm/v1/worker/gpu_worker.py` | `Worker.determine_available_memory` (571), `compile_or_warm_up_model` (820) |
| | `vllm/utils/mem_utils.py`, `vllm/v1/worker/utils.py` | `memory_profiling` (230), `request_memory` |
| Cache defaults (4.3, 4.7) | `vllm/config/cache.py` | `CacheConfig` (block size 16, `gpu_memory_utilization` 0.92, hash algorithm) |
| Executors (5.1) | `vllm/v1/executor/abstract.py` | `Executor.get_class` (52) |
| | `vllm/v1/executor/multiproc_executor.py` | `MultiprocExecutor` (111), `collective_rpc`, `_get_output_rank`, `WorkerProc` |
| | `vllm/v1/executor/ray_executor_v2.py` (Ray default), `ray_executor.py` (legacy) | `RayWorkerProc` (79), `RayExecutorV2` (239), `_init_executor` (284), `start_worker_monitor` (487). In `ray_executor.py`: `RayDistributedExecutor` (66), `_compiled_ray_dag` (543) |
| | `vllm/envs.py`, `vllm/config/parallel.py` | `VLLM_USE_RAY_V2_EXECUTOR_BACKEND` (935, default `"1"`). `ParallelConfig.__post_init__` backend default (989–1034) |
| | `vllm/distributed/device_communicators/shm_broadcast.py` | `MessageQueue`, `ShmRingBuffer` |
| Model runner V2, the default (5.3) | `vllm/v1/worker/gpu/model_runner.py` | `GPUModelRunner` (183), `profile_run` (934), `capture_model` (989), `finish_requests` (1082), `add_requests` (1111), `update_requests` (1166), `gather_batch_req_state` (1206), `prepare_inputs` (1259). Also `prepare_attn` (1460), `sample` (1496), `postprocess_sampled` (1576), `execute_model` (1616), `sample_tokens` (1982), `sort_batch_req_ids` (2317) |
| | `vllm/v1/worker/gpu/states.py` | `RequestState` (9, `last_sampled_tokens` 65) |
| | `vllm/v1/worker/gpu/input_batch.py` | `InputBatch` (39), `prepare_prefill_inputs` (307), `prepare_pos_seq_lens` (371), `combine_sampled_and_draft_tokens` (453), `get_num_sampled_and_rejected` (523), `post_update` (604) |
| | `vllm/v1/worker/gpu/block_table.py` | `BlockTables` (17), `append_block_ids` (112), `gather_block_tables` (148), `compute_slot_mappings` (190), `_compute_slot_mappings_kernel` (276) |
| | `vllm/config/vllm.py` | `VllmConfig.use_v2_model_runner` (701), `ROCM_DEFAULT_MRV1_ARCHITECTURES` (75), `_get_v2_model_runner_unsupported_features` (3023) |
| Model runner V1, fallback (5.4) | `vllm/v1/worker/gpu_model_runner.py` | `GPUModelRunner` (479), `_update_states` (1192), `_prepare_inputs` (1951), `execute_model` (4149), `sample_tokens` (4530), `profile_run` (6406), `capture_model` (6752) |
| | `vllm/v1/worker/gpu_input_batch.py` | `InputBatch` (90), `condense` |
| | `vllm/v1/worker/block_table.py` | `BlockTable.compute_slot_mapping` (201), `MultiGroupBlockTable` |
| Compilation, CUDA graphs (5.5) | `vllm/config/compilation.py` | `CompilationMode` (37), `CUDAGraphMode` (53), `CompilationConfig._attention_ops` |
| | `vllm/compilation/backends.py` | `split_graph` (549), `VllmBackend` (801), `CompilerManager` |
| | `vllm/compilation/piecewise_backend.py`, `cuda_graph.py`, `decorators.py` | `PiecewiseBackend` (86), `CUDAGraphWrapper` (145), `support_torch_compile` |
| | `vllm/v1/cudagraph_dispatcher.py` | `CudagraphDispatcher` |
| | `vllm/config/vllm.py` | `_set_cudagraph_sizes` (2360), `OptimizationLevel` (129), `max_concurrent_batches` |
| Parallelism (5.6) | `vllm/distributed/parallel_state.py` | `initialize_model_parallel` (1967) |
| | `vllm/distributed/device_communicators/cuda_communicator.py` | `CudaCommunicator.all_reduce` (335) |
| | `vllm/config/parallel.py` | `ParallelConfig.__post_init__` (executor default) |
| Attention interface (6.1) | `vllm/v1/attention/backend.py` | `AttentionBackend` (58), `CommonAttentionMetadata` (386), `AttentionCGSupport` (559), `AttentionMetadataBuilder`, `AttentionImpl` |
| Backend selection (6.3) | `vllm/v1/attention/selector.py`, `vllm/platforms/cuda.py` | `get_attn_backend` (105), `_get_backend_priorities` (83), `CudaPlatformBase.get_attn_backend_cls` |
| Backends (6.2–6.4) | `vllm/v1/attention/backends/flash_attn.py`, `fa_utils.py`, `flashinfer.py`, `triton_attn.py`, `mla/` | `FlashAttentionImpl.forward` (1105+), `get_flash_attn_version` (74), `FlashInferBackend` (397) |
| | `vllm/v1/attention/backends/utils.py` | `reorder_batch_to_split_decodes_and_prefills` (878), `split_decodes_and_prefills` |
| | `vllm/model_executor/layers/attention/attention.py`, `vllm/forward_context.py` | `Attention`, custom ops `unified_attention_with_output`, `set_forward_context` |
| Sampling, MRV2 (7.1–7.2) | `vllm/v1/worker/gpu/sample/sampler.py` | `Sampler` (42), `__call__` (134), `apply_sampling_params` (223), `sample` (275) |
| | `vllm/v1/worker/gpu/sample/gumbel.py`, `logit_bias.py` | `tl_rand32` (66), `gumbel_noised_argmax` (165), `gumbel_sample` (326). In `logit_bias.py`: `LogitBiasState` (25) |
| Sampling, MRV1 | `vllm/v1/sample/sampler.py` | `Sampler` (21) |
| | `vllm/v1/sample/ops/topk_topp_sampler.py` | `flashinfer_sampler_supported` (77, used by both runners), `random_sample` (544), `flashinfer_sample` |
| | `vllm/v1/sample/logits_processor/` | `BUILTIN_LOGITS_PROCESSORS`, `MinPLogitsProcessor` (23), `LogitBiasLogitsProcessor`, `MinTokensLogitsProcessor` |
| Structured output (7.3) | `vllm/v1/structured_output/__init__.py`, `utils.py` | `StructuredOutputManager` (36), `grammar_init`, `grammar_bitmask`. MRV1 `apply_grammar_bitmask` (101) |
| | `vllm/v1/worker/gpu/structured_outputs.py` | MRV2 `StructuredOutputsWorker` (38), `apply_grammar_bitmask` (58) |
| Speculative decoding, MRV2 (7.4) | `vllm/v1/worker/gpu/spec_decode/rejection_sampler.py`, `rejection_sampler_utils.py` | `RejectionSampler` (77), `__call__` (289). In `rejection_sampler_utils.py`: `_rejection_kernel` (485), `_resample_kernel` (730), `rejection_sample` (998) |
| Speculative decoding, MRV1 | `vllm/v1/sample/rejection_sampler.py` | `RejectionSampler` (45), `rejection_random_sample_kernel` (829), `sample_recovered_tokens_kernel` (1004) |
| | `vllm/v1/spec_decode/` | `NgramProposer` (`ngram_proposer.py`), `EagleProposer` (`eagle.py`), `SpecDecodeBaseProposer` (`llm_base_proposer.py`), `metrics.py` |
| | `vllm/config/speculative.py` | `SpeculativeConfig`, `MTPModelTypes`, `EagleModelTypes` |
| Quantization (8.1) | `vllm/model_executor/layers/quantization/__init__.py` | `QuantizationMethods`, `get_quantization_config` (112) |
| | `.../quantization/fp8.py`, `auto_gptq.py`, `auto_awq.py` | `Fp8Config`, `Fp8LinearMethod`, `AutoGPTQConfig`, `AutoAWQConfig` |
| | `vllm/model_executor/kernels/linear/__init__.py` | `_POSSIBLE_KERNELS` (500), `_POSSIBLE_FP8_KERNELS`, `choose_mp_linear_kernel` |
| | `vllm/config/quantization.py` | `_ONLINE_SHORTHANDS` |
| Weight loading (8.3) | `vllm/model_executor/model_loader/` | the loader registry (`__init__.py`), `BaseModelLoader.load_model` (56), `DefaultModelLoader` (50), `weight_utils.safetensors_weights_iterator` |
| | `vllm/config/load.py` | `LoadConfig.load_format`, `safetensors_load_strategy` |
| Multi-LoRA (9) | `vllm/config/lora.py`, `vllm/lora/` | `LoRAConfig`, `LoRARequest`, `LoRAModelManager` (77), `LRUCacheLoRAModelManager`, `LRUCacheWorkerLoRAManager`, `PunicaWrapperGPU` |
| Multimodal (9) | `vllm/multimodal/hasher.py`, `vllm/v1/core/encoder_cache_manager.py` | `MultiModalHasher`, `EncoderCacheManager` (19) |
| KV connectors (10) | `vllm/distributed/kv_transfer/kv_connector/v1/base.py` | `KVConnectorBase_V1` (178), `KVConnectorRole` |
| | `.../kv_connector/factory.py` | connector registry (`NixlConnector` at 178) |
| | `.../kv_connector/v1/nixl/pull_scheduler.py`, `tp_mapping.py` | `get_num_new_matched_tokens` (34), `request_finished` |
| | `vllm/config/kv_transfer.py` | `KVTransferConfig`, `kv_role` |
| Metrics and logs (12) | `vllm/v1/metrics/loggers.py` | `LoggingStatLogger` (104), `PrometheusStatLogger` (454), `vllm:num_requests_waiting_by_reason` (528) |
| | `vllm/v1/metrics/stats.py` | `IterationStats`, `PrefixCacheStats` (117). Its `record` (132) keeps preempted re-admissions in a separate count. Also `update_from_finished_request` (532) |
| Debug settings (13) | `vllm/envs.py`, `vllm/config/profiler.py`, `vllm/entrypoints/serve/profile/api_router.py` | environment variables, `ProfilerConfig`, `/start_profile`, `/stop_profile` |

---

## Every file read for the primer

The list has 132 files of the vLLM repository and two external READMEs. The primer author read each of the 132 vLLM
files completely or in the sections that the primer cites.

- **Engine and API (18):** `vllm/v1/engine/{__init__,core,core_client,async_llm,llm_engine,input_processor,output_processor,detokenizer,parallel_sampling}.py`,
  `vllm/entrypoints/openai/api_server.py`, `vllm/entrypoints/openai/chat_completion/{api_router,serving,protocol}.py`,
  `vllm/entrypoints/launchers/api_server/entry.py`, `vllm/entrypoints/cli/serve.py`,
  `vllm/entrypoints/serve/{profile,lora}/api_router.py`, `vllm/renderers/online_renderer.py`.
- **Scheduling and requests (9):** `vllm/v1/core/sched/{scheduler,async_scheduler,output,request_queue,utils,interface}.py`,
  `vllm/v1/request.py`, `vllm/v1/outputs.py`, `vllm/sampling_params.py`.
- **KV cache (9):** `vllm/v1/core/{kv_cache_manager,block_pool,kv_cache_utils,single_type_kv_cache_manager,kv_cache_coordinator,encoder_cache_manager}.py`,
  `vllm/v1/kv_cache_interface.py`, `vllm/utils/{hashing,mem_utils}.py`.
- **Workers, executors, distributed (22):** `vllm/v1/worker/{gpu_worker,gpu_model_runner,gpu_input_batch,block_table,utils}.py`,
  `vllm/v1/worker/gpu/{README.md,model_runner.py,states.py,input_batch.py,block_table.py,sample/gumbel.py,sample/sampler.py}`,
  `vllm/v1/executor/{abstract,multiproc_executor,ray_executor,ray_executor_v2,uniproc_executor}.py`, `vllm/v1/cudagraph_dispatcher.py`,
  `vllm/distributed/device_communicators/{shm_broadcast,cuda_communicator}.py`, `vllm/distributed/parallel_state.py`,
  `vllm/forward_context.py`.
- **Compilation (5):** `vllm/compilation/{backends,piecewise_backend,cuda_graph,decorators}.py`, `vllm/config/compilation.py`.
- **Attention (11):** `vllm/v1/attention/{backend,selector}.py`, `vllm/v1/attention/backends/{flash_attn,flashinfer,triton_attn,fa_utils,utils}.py`,
  `vllm/v1/attention/backends/mla/{flashmla,triton_mla}.py`, `vllm/platforms/cuda.py`,
  `vllm/model_executor/layers/attention/attention.py`.
- **Sampling, structured output, speculation (16):** `vllm/v1/sample/{sampler,rejection_sampler}.py`,
  `vllm/v1/sample/ops/topk_topp_sampler.py`, `vllm/v1/sample/logits_processor/{__init__,builtin,interface}.py`,
  `vllm/v1/structured_output/{__init__,utils}.py`, `vllm/v1/spec_decode/{eagle,ngram_proposer,llm_base_proposer,metrics}.py`,
  and MRV2's `vllm/v1/worker/gpu/{structured_outputs.py,sample/logit_bias.py,spec_decode/rejection_sampler.py,spec_decode/rejection_sampler_utils.py}`.
- **Quantization and loading (13):** `vllm/model_executor/layers/quantization/{__init__,fp8,auto_gptq,auto_awq}.py`,
  `vllm/model_executor/kernels/linear/__init__.py`, `vllm/model_executor/kernels/linear/mixed_precision/{marlin,machete}.py`,
  `vllm/model_executor/model_loader/{__init__,base_loader,default_loader,weight_utils}.py`, `vllm/config/{quantization,load}.py`.
- **LoRA, multimodal, KV transfer (12):** `vllm/config/{lora,kv_transfer}.py`, `vllm/lora/{request,model_manager,worker_manager}.py`,
  `vllm/lora/punica_wrapper/punica_gpu.py`, `vllm/multimodal/hasher.py`,
  `vllm/distributed/kv_transfer/kv_connector/factory.py`, `vllm/distributed/kv_transfer/kv_connector/v1/base.py`,
  `vllm/distributed/kv_transfer/kv_connector/v1/nixl/{connector,pull_scheduler,tp_mapping}.py`.
- **Configuration, metrics, build (17):** `vllm/config/{vllm,cache,scheduler,parallel,model,speculative,structured_outputs,profiler,observability}.py`,
  `vllm/engine/arg_utils.py`, `vllm/envs.py`, `vllm/v1/metrics/{loggers,stats}.py`, `pyproject.toml`, `vllm/version.py`,
  `CMakeLists.txt`, `docker/Dockerfile`.
- **Other engines (2):** `sgl-project/sglang/README.md`, `NVIDIA/TensorRT-LLM/README.md` (main, fetched 2026-09-26).

---

## How to read the code: four sittings of about two hours

Keep the primer open beside the code. Each slot names the primer section that goes with it. Read with a question
in mind, not from top to bottom.

The pace: you read dense engine code at approximately 8–12 lines a minute when you trace it with the primer open.
Thus each slot in the tables of the four sittings names line ranges (at `5840d95`) and the branches to step over on
a first read. Each slot also gives the number of lines that stay after you step over those branches. No slot asks for more
than 12 lines a minute. Most of the 960 lines of `Scheduler.schedule` are conditional branches for connectors,
encoders, Mamba and data parallelism.

In the slots for the model runner, you read **Model Runner V2**, the default (primer 1.4). MRV1 is an optional contrast at the end. The
total time to read is about 8 h 35 min. The notebook adds about 1.5 h.

### Sitting 1: the engine loop and the scheduler (2 h 10 min)

| Time | Lines | Read | Question to answer | Primer |
|---|---|---|---|---|
| 0:00–0:30 | 318 | the message classes. In `vllm/v1/engine/__init__.py`: `EngineCoreRequest` 109–169, `EngineCoreOutputs` 256–284. In `vllm/v1/request.py`: `Request.__init__` 84–185 (the attributes down to `num_computed_tokens`) and `RequestStatus` 370–397. In `vllm/v1/core/sched/output.py`: `SchedulerOutput` 232–329 | What crosses each process boundary? | 2.3 |
| 0:30–0:55 | 210 | `vllm/v1/engine/core.py`: `step` (633–662), `EngineCoreProc.run_busy_loop` (1473–1484), `process_input_sockets` (1757–1857), `process_output_sockets` (1859–1925). Leave `step_with_batch_queue` for sitting 3 | What does one engine iteration do, and what runs on which thread? | 1.3, 2.1, 3.8 |
| 0:55–1:35 | 302 | `vllm/v1/core/sched/scheduler.py`: `schedule`, lines 557–866 only. These lines are the budget setup (557–623) and the RUNNING pass (624–857), with its preemption loop around `allocate_slots` (743). Step over the `defer_prefills` and `ec_connector` branches (653–674). Also step over the Mamba-alignment, encoder and `_reserve_prefill_lookahead` branches (690–719). Then read `_preempt_request` (1539–1582) | When does the pass skip a RUNNING request (`continue`), and when does the pass stop (`break`)? Which request is the victim? | 3.3, 3.7 |
| 1:35–2:10 | 206 | the WAITING pass, 868–1344. Read the head and blocked-status checks (872–909), the LoRA check (911–922) and the local prefix lookup (931–940). Then read the token count (1073–1130), the `allocate_slots` call (1214–1227) and the state updates after admission (1257–1330). Step over the connector block (941–1013) and the Mamba and encoder branches (1132–1170) | Replay the §3.5 table by hand, then the §3.7 table. Why does the scheduler refuse R2 while its blocks are still cached? | 3.3–3.7, 9 |

### Sitting 2: the KV cache (1 h 50 min), then the notebook (about 1.5 h)

| Time | Lines | Read | Question to answer | Primer |
|---|---|---|---|---|
| 0:00–0:40 | 460 | `vllm/v1/core/kv_cache_manager.py`: `allocate_slots` (371–608). Read the layout in its docstring first, then the full-sequence check 515–531 and the per-step check after it. Then `get_computed_blocks` (264–321) and `record_prefix_cache_stats` (253–262). In `single_type_kv_cache_manager.py`: `get_num_blocks_to_allocate` (180–265), `free` (578–586) and `FullAttentionManager.find_longest_cache_hit` phase 1 (745–803). Phase 2 applies only when the hash block is smaller than the cache block | Where exactly do the 150 blocks of §3.7 come from? | 3.6, 4.4, 4.5 |
| 0:40–1:10 | 336 | `vllm/v1/core/block_pool.py`: `BlockHashToBlockMap` (34–132, its NOTE #1), `cache_full_blocks` (225–343), `get_new_blocks` (668–702), `_maybe_evict_cached_block` (731–752), `touch` (754–770), `free_blocks` (776–807), `get_usage` (879–890) | Which block does `get_new_blocks` give, and what does the pool do with the hash of that block? | 4.2–4.6 |
| 1:10–1:50 | 442 | `vllm/v1/core/kv_cache_utils.py`: `KVCacheBlock` (177–239), `FreeKVCacheBlockQueue` (247–497, with `popleft_n` 338, `remove` 372, `prepend_n` 417, `append_n` 438), `generate_block_hash_extra_keys` (611–647), `hash_block_tokens` (650–680), `get_request_block_hasher` (827–886). Then do the notebook | Trace the eviction order of §4.6 | 4.2–4.6 |

### Sitting 3: the step's aftermath, the memory budget and the attention backend (2 h 15 min)

| Time | Lines | Read | Question to answer | Primer |
|---|---|---|---|---|
| 0:00–0:45 | 507 | `scheduler.py: update_from_output`: the per-request loop and the removal of stopped requests (2015–2238). Step over the connector, pooling and stats branches inside the loop. Then `_update_request_with_output` (2413–2430), `_free_request` (2628–2657), `vllm/v1/core/sched/utils.py: check_stop` (98–140), `async_scheduler.py` (all 78 lines) and `core.py: step_with_batch_queue` (673–786) | What changes after the rejection of a draft? When do the blocks of a request become free? | 3.8, 3.9 |
| 0:45–1:30 | 498 | `vllm/v1/worker/gpu_worker.py: determine_available_memory` (571–740). In `kv_cache_utils.py`: `_check_enough_kv_cache_memory` (889–926), `get_kv_cache_config_from_groups` (1658–1817). Then `core.py: _initialize_kv_caches` (258–387) | Calculate the budget of §4.7 again, for your GPU | 4.7 |
| 1:30–2:15 | 475 | `vllm/v1/attention/backends/flash_attn.py: FlashAttentionImpl.forward` (1230–1508). In `vllm/platforms/cuda.py`: `CudaPlatformBase.get_attn_backend_cls` (438–536) and `_get_backend_priorities` (83–179) | Which backend does your GPU get, and why? | 6 |

### Sitting 4: the GPU side (MRV2) and the front end (2 h 20 min)

| Time | Lines | Read | Question to answer | Primer |
|---|---|---|---|---|
| 0:00–0:50 | 555 | `vllm/v1/worker/gpu/model_runner.py`: `execute_model` (1616–1978), the `not dummy_run` path only. Step over these branches: encoder-decoder 1669–1691, dummy-run 1727–1760, DCP 1761–1777, micro-batch 1778–1787, non-first-PP 1855–1872, EPLB 1873–1890 and non-last-PP 1952–1970. Then `prepare_inputs` (1259–1458) and `prepare_attn` (1460–1478). Then read `gpu/block_table.py: compute_slot_mappings` (190–221) and its kernel (276–355) | Calculate the slot of one token by hand. What crosses from the host in each step? | 5.3 |
| 0:50–1:35 | 520 | `sample_tokens` (1982–2165), `sample` (1496–1574), `postprocess_sampled` (1576–1604). In `gpu/sample/sampler.py`: `__call__` (134–221), `apply_sampling_params` (223–273), `sample` (275–322). Then `gpu/sample/gumbel.py: gumbel_noised_argmax` (165–205) | How does a sampled token become the input of the next step without a host sync? Where does the randomness come from? | 7.1, 7.2, 7.4 |
| 1:35–2:20 | 477 | `vllm/v1/engine/async_llm.py`: `generate` (666–791), `_run_output_handler` (793–874). Then `output_processor.py: process_outputs` (641–770), `detokenizer.py: BaseIncrementalDetokenizer.update` (96–142) and `vllm/engine/arg_utils.py: get_batch_defaults` (2823–2914) | Where does vLLM measure TTFT? Where does vLLM catch stop strings? Which defaults did your GPU get? | 2.4, 11, 12 |

### After the four sittings

These parts stay after the four sittings. Read them at the same pace:

- The request-state updates of MRV2 (`finish_requests`/`add_requests`/`update_requests`, 1082–1204), and the
  `gpu/input_batch.py` kernels that apply them on the GPU (307–545). Together, they are approximately 360 lines,
  and they take about 35 minutes.
- The `_rejection_kernel` of the rejection sampler (`gpu/spec_decode/rejection_sampler_utils.py`, 485–693, about 20
  minutes, §7.4).
- `kv_cache_utils.py: get_kv_cache_configs` (2650–2800, about 15 minutes, §4.7).
- The metric definitions in `vllm/v1/metrics/loggers.py` (`PrometheusStatLogger.__init__`, 463–1001, a fast read of
  45 minutes, §12).

An optional contrast takes about an hour. In the MRV1 file `vllm/v1/worker/gpu_model_runner.py`, read
`_update_states` (1192–1562) and `_prepare_inputs` (1951–2275). Together, they are approximately 700 lines. Compare
them with the MRV1-versus-MRV2 table in primer 5.4.

For the next sessions, select by interest:

- compilation and graphs (`vllm/compilation/`, `vllm/config/compilation.py`,
  `vllm/config/vllm.py: _set_cudagraph_sizes` 2360, §5.5),
- executors and Ray (`vllm/v1/executor/`, §5.1),
- KV connectors (`vllm/distributed/kv_transfer/`, §10),
- speculative decoding proposers (`vllm/v1/spec_decode/`, §7.4).

Tips:

- `git log -L :schedule:vllm/v1/core/sched/scheduler.py` shows how the scheduler changed over time.
- The tests under `tests/v1/core/` (for example the prefix caching and scheduler tests) are the fastest executable
  specification of the cache and scheduler behaviour.
- To see that behaviour live, use the one-process recipe in primer §13.2.

---

## What moved by v0.36.0 (2026-12-24)

Use this section if you read a current release and not `5840d95`. A comparison of the two source trees on 2026-12-27
looked for 316 symbols of this map `(verify)`:

- 268 symbols are in the same file. Only 19 of them are at the same line, thus search for the name.
- 16 symbols moved, have a new name or are now part of a different function.
- 32 symbols do not exist at v0.36.0.

The comparison did not find 9 more names, nested or inherited, in either tree. The 316 symbols do not include them.

You can still do each of the four sittings on v0.36.0. In sitting 1, `Scheduler.schedule` is at lines 802–2033. In
sitting 3, the two functions of `kv_cache_utils.py` are in the new `kv_cache_planning.py`. After the sittings, the MRV1
contrast, `get_kv_cache_configs` and the proposers of `spec_decode/` are gone.

**Moved, renamed or merged (16).** The paths are relative to `vllm/v1/` if they do not start with `vllm/`.

| Symbol at `5840d95` | At v0.36.0 (line) |
|---|---|
| `Scheduler._try_promote_blocked_waiting_request` | `Scheduler._handle_blocked_waiting_request`, `core/sched/scheduler.py` (4143) |
| `Scheduler._reserve_prefill_lookahead` | `Scheduler._clip_prefill_chunk_end`, `core/sched/scheduler.py` (772) |
| `AsyncScheduler._update_request_with_output` | part of `Scheduler._update_request_with_output`, `core/sched/scheduler.py` (3279) |
| `get_kv_cache_groups` | `core/kv_cache_planning.py` (924) |
| `get_kv_cache_configs` | `plan_kv_cache`, `core/kv_cache_planning.py` (1300) |
| `get_kv_cache_config_from_groups` | `core/kv_cache_planning.py` (505), with a plug-in interface in `core/kv_cache_config_builder.py` (55) |
| `_check_enough_kv_cache_memory` | `core/kv_cache_planning.py` (101) |
| `_auto_fit_max_model_len` | `core/kv_cache_planning.py` (1143) |
| `_get_kv_cache_bytes_per_block` | `core/kv_cache_planning.py` (438) |
| `_get_kv_cache_groups_uniform_page_size` | `core/kv_cache_planning.py` (298) |
| `unify_kv_cache_spec_page_size` | `core/kv_cache_planning.py` (216) |
| `AttentionSpec.page_size_bytes` | inherited from `KVCacheSpec.page_size_bytes`, `kv_cache_interface.py` (247) |
| `SlidingWindowSpec.max_admission_blocks_per_request` | `SlidingWindowManager.max_admission_blocks`, `core/single_type_kv_cache_manager.py` (1130) |
| `Worker.get_kv_cache_spec` | `Worker.get_kv_cache_layer_configs`, `worker/gpu_worker.py` (982) |
| `apply_grammar_bitmask` (`structured_output/utils.py`) | `worker/gpu/structured_outputs.py` (20) |
| `VllmConfig._get_v2_model_runner_unsupported_features` | `VllmConfig._get_model_runner_unsupported_features`, `vllm/config/vllm.py` (3572) |

**Removed (32).** On a current checkout, you cannot find the rows of this map that name these symbols.

| Group | Symbols | First release without them |
|---|---|---|
| MRV1 runner (7) | `GPUModelRunner` of `gpu_model_runner.py`, `_update_states`, `_prepare_inputs`, `execute_model`, `sample_tokens`, `profile_run`, `capture_model` | v0.34.0 |
| MRV1 batch, tables, graphs (6) | `InputBatch`, `condense`, `BlockTable.compute_slot_mapping`, `MultiGroupBlockTable`, `CudagraphDispatcher`, `reorder_batch_to_split_decodes_and_prefills` | v0.34.0 |
| MRV1 sampling (9) | `Sampler`, `Sampler.forward`, `random_sample`, `MinPLogitsProcessor`, `LogitBiasLogitsProcessor`, `MinTokensLogitsProcessor`, `RejectionSampler`, `rejection_random_sample_kernel`, `sample_recovered_tokens_kernel`. The classes in use are in `worker/gpu/sample/` and `worker/gpu/spec_decode/`. | v0.34.0 |
| MRV1 proposers (3) | `NgramProposer`, `EagleProposer`, `SpecDecodeBaseProposer`. The drafters in use are in `worker/gpu/spec_decode/`. | v0.34.0 |
| Selection of the runner (3) | `VllmConfig.use_v2_model_runner`, `ROCM_DEFAULT_MRV1_ARCHITECTURES`, `_get_v1_model_runner_unsupported_features` | v0.34.0 |
| Legacy Ray (2) | `RayDistributedExecutor`, `_compiled_ray_dag` | v0.33.0 |
| Cache specs (2) | `FullAttentionSpec`, `SlidingWindowSpec` | v0.35.0 |

**Removed paths (16).** The primer and this map name these files and folders, and v0.36.0 does not have them:

- `vllm/v1/worker/{gpu_model_runner,gpu_input_batch,block_table}.py`, `vllm/v1/worker/gpu/README.md`,
- `vllm/v1/cudagraph_dispatcher.py`, `vllm/v1/executor/ray_executor.py`,
- `vllm/v1/sample/{sampler,rejection_sampler}.py`,
- `vllm/v1/sample/logits_processor/` with the three files that this map names (its `state.py` is also gone),
- `vllm/v1/spec_decode/{eagle,llm_base_proposer,ngram_proposer}.py`,
- `vllm/distributed/kv_transfer/kv_connector/v1/nixl/tp_mapping.py`.
