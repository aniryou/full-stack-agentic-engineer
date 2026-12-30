# GCP cheat sheet for long-running agents

This sheet gives the limits, the delivery semantics, the CLI and SDK snippets and the IAM roles that §5 of the topic [`PRIMER.md`](../../PRIMER.md) uses. On 5 Sep 2026, we made sure that the numbers agreed with the linked docs (verify). A second check on 2026-12-27 corrected the lines that have a later date. Quote the semantics. Before you rely on the numbers, examine them again.

## Delivery semantics (the thing to say first)

| Mechanism | Delivery | What that forces on you |
|---|---|---|
| Cloud Tasks | at-least-once | An idempotent handler. Named tasks, so that two enqueues of the same task become one task. |
| Pub/Sub push/pull | at-least-once (exactly-once only on pull subscriptions, regional) | An idempotent consumer, a dead-letter topic, an ack before the deadline. |
| Cloud Scheduler | at-least-once. It can send the tick two times. | A check of the due time, and a lease. |
| Cloud Workflows retries | the step runs again | Idempotent HTTP targets. |
| Cloud Run request retry | the client decides | Return 2xx only after a durable commit. |
| ADK `ResumabilityConfig` | at-least-once on a resume | Idempotent tools. Do not depend on `temp:`. |

## Cloud Run
* Services: the request timeout has a default of 300 s and a **maximum of 3600 s** (`--timeout`). After a 504, the container continues to run. Monitor the deadline and return early.
* Jobs: `--task-timeout` has a default of 10 min and can be **up to 168 h**. For GPU tasks, the limit was 1 h in September 2026. It is 12 h in Preview from 2026-10-30 (Cloud Run release notes). Set the tasks and the parallelism with `--tasks N --parallelism P`. Each task has its own retries. To pass parameters, use `gcloud run jobs execute JOB --update-env-vars=RUN_ID=…`.
* The deploy pattern: `gcloud run deploy agent --source . --no-allow-unauthenticated --service-account=$RUN_SA --set-env-vars=...`
* Docs: cloud.google.com/run/docs/configuring/request-timeout · /run/docs/configuring/task-timeout

## Cloud Tasks
* A named task removes duplicates. If a task used the name recently, Cloud Tasks returns `ALREADY_EXISTS`. The docs give approximately 1 h for queues that the API created, and up to 24 h on the quotas page. Use hashed ids that are not sequential.
* `schedule_time` can be up to **30 days** in the future. The retention is 31 days. The limit is 500 dispatches/s/queue. A task is ≤ 1 MiB. A batch create has ≤ 100 tasks.
* The queue configuration: `--max-dispatches-per-second`, `--max-concurrent-dispatches`, `--max-attempts`, `--min-backoff`, `--max-backoff`, `--max-doublings`.
* Retry settings on one task: `gcloud tasks create-http-task` has `--max-attempts`, `--max-retry-duration`, `--min-backoff`, `--max-backoff` and `--max-doublings`, which override the queue. `gcloud tasks batch-create` makes many tasks from a file. The two features are GA from 2026-09-30 (Cloud Tasks release notes). The commands are in the GA track of gcloud from 594.0.0 of 2026-11-17 (verify).
* HTTP target auth: `oidc_token{service_account_email, audience}`. For observability, the handler examines `X-CloudTasks-TaskRetryCount`.
* Python (refer to `core/transport.py`): `tasks_v2.CloudTasksClient().create_task(request=CreateTaskRequest(parent=queue_path, task=Task(name=task_path(...), http_request=HttpRequest(...), schedule_time=..., dispatch_deadline=...)))`.
* Docs: cloud.google.com/tasks/docs/quotas · /tasks/docs/common-pitfalls

## Pub/Sub
* The retention is up to 31 days (the default is 7). The ack deadline is 10–600 s. A message is ≤ 10 MB. Ordering keys are available, and each key has a throughput limit. You can filter messages by attributes.
* A push subscription sends messages to Cloud Run with `--push-auth-service-account`. The endpoint must respond before the ack deadline ends. Give long work to Cloud Tasks.
* For a dead-letter topic, use `--dead-letter-topic --max-delivery-attempts 5..100`.
* Exactly-once delivery is available only on pull subscriptions. It is not available for push.

## Cloud Scheduler
* `gcloud scheduler jobs create pubsub tick --schedule="*/5 * * * *" --topic=agent-ticks --message-body='{"kind":"tick"}' --time-zone=Asia/Singapore`
* Or use an HTTP target with `--oidc-service-account-email`. You can pause and resume jobs. A paused job does not accept `jobs run`.

## Cloud Workflows
* The maximum duration of an execution is **1 year**. The default timeout of `events.await_callback` is 43 200 s (12 h). Set this timeout explicitly. Callbacks are idempotent.
* Use `parallel` with `shared:` variables and `concurrency_limit`. Use `for … in`. Use `retry: predicate: ${http.default_retry_predicate}` with `backoff`. Use `sys.sleep` for poll loops. But Cloud Workflows bills each step, so use callbacks in place of poll loops when you can.
* Connectors poll GCP long-running operations for you. The default timeout is 1800 s, and for LROs it can be up to 1 year.
* Quotas: 10 000 concurrent executions per region (more executions go into a backlog), and 10 000 workflows per project.
* Docs: cloud.google.com/workflows/docs/creating-callback-endpoints · /workflows/quotas

## Firestore
* Transactions: `@firestore.transactional`. A transaction is optimistic, and Firestore retries it on contention. A transaction has no limit on the number of writes: Firestore removed the limit of 500 on 2023-03-29 (Firestore release notes). Some Firebase pages still print 500 (verify). A transaction has a time limit of 270 s (60 s idle) and a limit on the request size (the Firestore limits page, 2026-12-16). Keep external side effects out of a transaction.
* A document is ≤ 1 MiB. Keep the sustained writes to one document at ≈ 1/s. Use subcollections for large journals. Use TTL policies for idempotency keys.
* Emulator: `gcloud emulators firestore start --host-port=localhost:8080` and `FIRESTORE_EMULATOR_HOST`.

## ADK 2 (Python, `google-adk` 2.x)
```python
from google.adk.apps import App, ResumabilityConfig
from google.adk.apps.app import EventsCompactionConfig
from google.adk.tools import LongRunningFunctionTool
from google.adk.workflow import START, Workflow, node
from google.adk.events.request_input import RequestInput

app = App(name="x", root_agent=root, resumability_config=ResumabilityConfig(is_resumable=True),
          events_compaction_config=EventsCompactionConfig(compaction_interval=10, overlap_size=1))

@node(rerun_on_resume=True)          # this node interrupts: re-run it (re-check the world) on every wake-up;
def check(ctx):                      # False would mark it done and take the resume input as its output
    if not ready(): return RequestInput(interrupt_id="wake", message="not yet")
    ctx.route = "ready"

@node                                # side effect: finished nodes are never replayed by a resume of the same
def act(ctx): ...                    # invocation (a new invocation replays them), and it carries an idempotency key

wf = Workflow(name="w", edges=[(START, check, {"ready": act, "wait": park})])
# resume: runner.run_async(user_id, session_id, invocation_id=inv, new_message=Content(parts=[Part(function_response=FunctionResponse(id="wake", name="adk_request_input", response={...}))]))
```
* Session stores by URI: `sqlite+aiosqlite:///sessions.db`, `postgresql+asyncpg://user:pw@/db?host=/cloudsql/PROJ:REGION:INST`, `agentengine://RESOURCE_ID`. Artifacts: `file://`, `gs://`. Memory: `rag://`, `agentengine://`.
* State prefixes: `user:` (across sessions), `app:` (all users), `temp:` (one invocation), none (session).
* `get_fast_api_app(agents_dir=..., web=False, trigger_sources=["pubsub"], trigger_oidc_audience=AUDIENCE, trigger_oidc_service_accounts=[PUSH_SA], trace_to_cloud=True)`. From ADK 2.12 (2026-10-13), the app does not start if `trigger_sources` has no audience and no `trigger_auth_verifier` (verify). `AUDIENCE` is the value of `--push-auth-token-audience` on the push subscription. The default of that flag is the URL of the push endpoint. The built-in Pub/Sub trigger creates a new session for each message. To resume a session that exists, add your own `/wake`.
* From ADK 2.13 (2026-10-22), the default spans follow the newer OpenTelemetry GenAI conventions, and the `call_llm` span is gone. `ADK_TELEMETRY_SCHEMA_VERSION_OPT_IN=otel_semconv_1_36` restores the old spans (verify).
* `ResumabilityConfig` and `EventsCompactionConfig` are stable from ADK 2.14 of 2026-11-04 (verify).
* `runner.rewind_async(user_id=..., session_id=..., rewind_before_invocation_id=...)` rolls the state back to a point before a bad decision.
* Deploy to Agent Runtime (the former Vertex AI Agent Engine): `agentplatform.Client(project=PROJECT, location=LOCATION).runtimes.create(agent=AdkApp(agent=root), config={"staging_bucket": "gs://…", "requirements": ["google-cloud-aiplatform[agent_engines,adk]"]})`. `AdkApp` comes from `agentplatform.frameworks`. The old form, `vertexai.Client(...).agent_engines.create(...)`, still operates in `google-cloud-aiplatform` 2.13.0 and gives a deprecation warning (verify). Sessions: `VertexAiSessionService(project, location, agent_engine_id)`. Memory: `VertexAiMemoryBankService(...)`.

## Gemini via google-genai (Vertex, ADC)
```python
from google import genai
from google.genai import types
client = genai.Client(vertexai=True, project=PROJECT, location="us-central1")
resp = client.models.generate_content(model="gemini-3.8-flash", contents=[...],
        config=types.GenerateContentConfig(system_instruction=..., tools=[types.Tool(function_declarations=[...])],
                                           response_mime_type="application/json"))
```
The models as of Sep 2026: Gemini 3.8 Flash (the model for most work), 3.1 Pro (the top model), 3.5 Flash-Lite (the lowest cost). On 2026-12-27, the Gemini 4 family is current, with a 1M-token context, and Hydrogen is its model for high-volume agent steps. Gemini Helium (`gemini-helium`) is GA from 2026-12-18 for verified enterprise customers in select regions, and the table has no price for it. These are the list prices of 2026-12-27 (verify):

| Model | Input / output, per million tokens |
|---|---|
| Gemini 4 Argon, Gemini 4 Carbon | \$4.00 / \$20.00 |
| Gemini 4 Neon | \$3.00 / \$15.00 |
| Gemini 4 Hydrogen | \$1.50 / \$7.50 |
| Gemini 3.8 Flash (the default of this lab) | \$0.75 / \$3.75 through 2026-12-31, then \$1.50 / \$7.50 |

Use exact ids, for example `gemini-4-argon` (verify). An alias such as `gemini-flash-latest` can fail on a regional endpoint (verify).

## IAM sketch
* `sa-agent-run` (Cloud Run runtime): `roles/datastore.user`, `roles/cloudtasks.enqueuer`, `roles/pubsub.publisher`, `roles/aiplatform.user`, `roles/secretmanager.secretAccessor`.
* If the agent keeps its sessions or its memory in the platform (`agentengine://`), add `roles/aiplatform.sessionUser` and `roles/aiplatform.memoryUser`. `roles/aiplatform.user` does not include them from 2026-12-07 (platform release notes). The Terraform of this lab does not need them, because its state is in Firestore.
* `sa-tasks-invoker` (the push identity of Cloud Tasks and Pub/Sub): `roles/run.invoker` on the service only.
* `sa-workflows`: `roles/run.invoker`. Workflows call Cloud Run with `auth: type: OIDC`.
* Cloud Run: `--no-allow-unauthenticated`. Put the endpoints that persons use behind IAP.
