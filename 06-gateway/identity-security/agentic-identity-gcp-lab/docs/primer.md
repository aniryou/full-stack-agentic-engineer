# Identity & Security for Agentic Systems — A Primer with a GCP Reference Implementation

*The author wrote this primer on 5 September 2026, for the agent platform of Google Cloud. The sections have numbers, thus you can study one section at a time. Every section ends with "In one sentence" (the 30-second version). Most sections map to a module in `src/agentsec/` and a notebook in `notebooks/`. On that date, the author made sure that the facts about Google Cloud products agree with the documentation. Before you rely on the items in the Verify list (§13), examine them again.*

*On 27 December 2026, a second check compared these product facts with the sources that §13 names.*

---

## 0. The mental model in one page

An agent is a **workload that turns untrusted text into privileged actions**. Every security problem in this primer comes from that one sentence:

- *Untrusted text*: the model reads prompts, tool results, web pages, documents, and messages from other agents. The model cannot reliably find the difference between instructions and data. Anything that the agent reads is an attack surface.
- *Privileged actions*: the agent holds credentials and calls tools. Its blast radius is the union of everything that those credentials can do.
- *Workload*: it runs in some location, under some identity. You must be able to govern it like any other production system. It must have a name and permissions, you must be able to monitor it, and you must be able to revoke it.

Five ideas do most of the work. If you remember nothing else, remember these five:

1. **Every agent is a first-class principal.** It is not a shared service account, and it is not "the app". Each agent has one cryptographic identity, its own IAM bindings and its own audit trail. On Google Cloud, this is **Agent Identity** (SPIFFE-based, certificate-bound).
2. **Two authorities, always distinguished.** An agent acts either under its *own authority* (its identity and permissions) or *on behalf of a user* (delegated authority, the user's consent and permissions). Tokens, policy and logs must all show which authority applies. When the agent acts under delegated authority, they must show both identities.
3. **Least privilege per action, not per agent.** The credential for a tool call must have the scope of that call only. It must have the narrowest audience, the narrowest scope and the shortest lifetime. It must also be bound to the caller. Brokers and token exchange make per-action credentials low-cost.
4. **Deterministic controls outrank probabilistic ones.** Prompt-level defenses (Model Armor, instructions, classifiers) decrease the risk. IAM, network perimeters, allowlists and confirmation gates *bound* the risk. Make the design so that a fully hijacked model still cannot go outside the deterministic envelope.
5. **Observable by construction.** The system logs every tool call with the user, the agent, the decision and the trace ID. You can attribute every use of a credential. You can find anomalies. A revocation needs only one policy change.

The reference implementation puts these ideas into **four policy enforcement points (PEPs)** around the agent loop:

- the IAM/resource layer,
- the runtime callback layer (ADK plugin),
- the network/gateway layer (Agent Gateway + VPC Service Controls),
- the model-side guardrail layer (Model Armor).

It also has one **identity plane** (Agent Identity + Auth Manager + token exchange) that supplies all four.

---

## 1. Why agents break classical identity assumptions

Classical IAM has two kinds of principals. The first kind is **humans**: interactive, able to give consent, slow and MFA-protected. The second kind is **workloads**: non-interactive and deterministic, with a code path that does not change and one service account per deployment. Agents are in neither group. If you force agents into one of the two groups, the design fails in ways that you can predict.

![Three parties share one tool call: the user asks, the model selects the tool and its arguments from a context window that holds instructions and untrusted data in one channel, and the agent runtime makes the call with a credential, under its own authority or on behalf of the user.](agent-three-parties.svg)

*Read the chain from left to right: the user asks, the model selects the tool, and the agent runtime makes the call. The orange box is the context window, where instructions and untrusted data share one channel. The teal box is the agent runtime: it holds the credential and acts under one of the two authorities at the bottom right (§0, §3.2).*

| Assumption in classical IAM | What agents do instead | Consequence |
|---|---|---|
| The code of a workload sets its behavior | At runtime, the model selects the tools to call and their arguments. Untrusted input has an effect on this selection. | You cannot list what the workload "needs". You must bound what it *can* do, and put a gate on what it *does*. |
| One identity per deployment is sufficient | Dozens of agents can share a runtime. An agent can spawn sub-agents. One agent serves many users. | Shared identities make attribution and revocation impossible. You need per-agent identity plus per-user delegation. |
| Instructions come from the developer. Data comes from users. | Instructions and data arrive in the same channel (the context window). The model cannot cryptographically find the difference between them. | Prompt injection is not a bug that a patch can repair. It is a property of the medium. Treat every input as untrusted, and enforce policy outside the model. |
| The caller of an API is the entity that decided to call it | The *model* decided. The *agent runtime* did the call. The *user* asked for a fully different thing. | The "confused deputy" problem is the default state of an agent, not an edge case. |
| Long-lived secrets with an occasional rotation are acceptable for workloads | Agents do arbitrary reasoning on content. An attacker can write some of that content so that it exfiltrates secrets from the context or the environment of the agent. | Assume that a long-lived credential in the reach of an agent can leak. Use short-lived, sender-constrained tokens that the issuer gives just in time. |

Two well-known framings are useful here:

- **The lethal trifecta** (Simon Willison) has three legs. They are (a) access to private data, (b) exposure to untrusted content, and (c) a way to communicate externally. If an agent has all three, an attacker can make it exfiltrate data. Remove one leg, or put a deterministic gate on it.
- **Google's three principles for secure agents** (2025) are these. Agents must have *well-defined human controllers*. Agent *powers must be limited*. Agent *actions and planning must be observable*. Google uses these principles together with a hybrid defense: deterministic runtime policy enforcement plus reasoning-based defenses (model hardening, classifiers).

**In one sentence:** "An agent is a workload. At runtime, a model that reads untrusted input selects the behavior of the workload. Thus I do not try to predict what it needs. I bound what it can do: I give it its own identity, and I limit the credential of each action to that action. I enforce policy outside the model, and I log everything with the identity of the user and the identity of the agent."

---

## 2. Threat model

Use the **OWASP Top 10 for Agentic Applications (2026)** as the shared vocabulary. More and more security teams and auditors know it. Map each risk to the control that bounds it.

| ID | Risk | Typical manifestation | Primary deterministic control | Supporting probabilistic control |
|---|---|---|---|---|
| ASI01 | Agent Goal Hijack | Prompt injection through a web page, a document, a ticket or an email changes the objective of the agent | Tool allowlist and confirmation gates outside the model, egress allowlist | Model Armor prompt-injection filter, instruction hierarchy |
| ASI02 | Tool Misuse & Exploitation | A legitimate tool gets malicious arguments (`send_email` to the attacker, `run_query` with `DROP`) | Validation of the argument schema, read/write/destructive tiers, per-tool scopes, VPC-SC `mcp.tool.is_read_only` | Output screening |
| ASI03 | Identity & Privilege Abuse | A shared service account with broad roles, a user token that the agent replays for an unrelated purpose | Per-agent identity, delegated tokens with audience + scope, deny policies, Principal Access Boundaries | — |
| ASI04 | Agentic Supply Chain | Malicious MCP server, poisoned tool description, compromised package | Agent Registry allowlist, a gateway that routes only to registered resources, pinned dependencies, signed agent cards | Scans of tool descriptions |
| ASI05 | Unexpected Code Execution | Model-generated code runs with the credentials of the agent | Sandboxed execution (Agent Sandbox) with no ambient credentials, a separate identity for executors | — |
| ASI06 | Memory & Context Poisoning | Injected content stays in session memory or a RAG index, and the agent replays it later | Provenance tags on stored content, per-user/per-tenant memory isolation, a gate on writes to memory | Screening before the agent stores the content |
| ASI07 | Insecure Inter-Agent Communication | A sub-agent trusts the caller without auth, A2A over plain HTTP, forwarded tokens | mTLS/DPoP-bound tokens, A2A `securitySchemes`, audience validation, no token passthrough | — |
| ASI08 | Cascading Failures | One hijacked agent starts a chain of tool calls across agents | Per-hop authorization, budgets and rate limits, circuit breakers, human checkpoints on high-impact chains | Anomaly detection |
| ASI09 | Human-Agent Trust Exploitation | Confident, incorrect summaries cause a person to approve harm | Confirmation UIs that show *what will actually execute* (tool, args), not the summary of the model | — |
| ASI10 | Rogue Agents | An agent continues to operate outside policy, orphaned deployments | Central registry, an identity that nobody can share or impersonate, a kill switch through IAM deny / perimeter, anomaly and threat detection | — |

Two habits make a threat model credible when you draw it on a whiteboard:

- **Draw the trust boundaries, then the data flows that cross them.** For a typical customer-support agent, data crosses these boundaries:

    - user and front-end,
    - front-end and agent runtime,
    - agent and model endpoint,
    - agent and MCP servers/tools,
    - agent and peer agents,
    - agent and memory/session store,
    - agent and the open internet (if any).

    Each flow across a boundary gets an identity, a policy and a log.

- **Ask "what if the model is fully adversarial?"** for each tool. If the answer is "it can do X, and nothing outside the model stops it", X is your risk. Then add the deterministic control.

```mermaid
flowchart TB
    accTitle: Flows go from the user through the front-end to the agent runtime, and from it to six destinations, each with its OWASP risks.
    U(["User"]) -- "ASI09" --> FE["Front-end"]
    FE -- "identity and consent" --> AG["Agent runtime<br/>ASI03, ASI10"]
    AG --> M["Model<br/>endpoint<br/>ASI01"]
    AG --> T["MCP servers<br/>and tools<br/>ASI02, ASI04"]
    AG --> P["Peer agents<br/>ASI07, ASI08"]
    AG --> MEM[("Memory and<br/>session store<br/>ASI06")]
    AG --> NET["The open<br/>internet<br/>ASI01"]
    AG --> SB[["Code<br/>execution<br/>ASI05"]]
```

*The arrows are the flows that cross a trust boundary, with the OWASP risks of §2 that appear on them. Each flow gets an identity, a policy and a log. ASI03 and ASI10 are risks of the agent itself.*

**In one sentence:** "I use the agentic top ten of OWASP as the checklist. But the design question is always the same. Assume that an attacker hijacked the model. What is the worst thing that it can do with the credentials and tools that it holds? Which control outside the model stops it?"

---

## 3. The identity model for agents

### 3.1 Principals

An agentic system has more principals than a classical app. Name all of them:

- **User**: the human controller. An IdP (Google Workspace / Cloud Identity, Okta, Entra) authenticates the user. The user gives consent for what the agent can do on their behalf.
- **Agent**: the workload that runs the agent loop. It must have its own identity. On Google Cloud, this is an **Agent Identity** SPIFFE ID such as `spiffe://agents.global.org-123.system.id.goog/resources/aiplatform/projects/987/locations/us-central1/reasoningEngines/support-agent`. In IAM, the form of this identity is `principal://agents.global.org-123.system.id.goog/resources/aiplatform/...`.
- **Tool / resource server**: an MCP server, an API, a database. It has its own identity for mTLS and for its own outbound calls. Most important, it is an OAuth **resource server** that validates the tokens issued *for it*.
- **Model endpoint**: Gemini on the Agent Platform. The agent authenticates to it. You can apply policy (Model Armor floor settings) at this boundary.
- **Peer agents**: other agents that the agent calls over A2A. Each peer agent has its own identity and Agent Card.
- **Operators / developers**: people with admin roles. They are a frequent blind spot: who can change the instructions or the tool list of the agent?

### 3.2 Own authority vs delegated authority

Every action of the agent is under one of two authorities. Make this explicit in code, tokens and logs:

- **Own authority**: the agent uses *its* identity and *its* IAM grants. Example: the agent writes traces to Cloud Logging or reads a shared knowledge base. It can also call a 2-legged-OAuth SaaS API with credentials that the organization gave *the agent*. Audit logs show only the identity of the agent.
- **Delegated authority (on behalf of a user)**: the agent acts with credentials that *the user consented to*, usually 3-legged OAuth. Example: the agent reads the user's calendar, creates a ticket as the user, or sends a query to BigQuery with the user's own dataset permissions. Audit logs must show **both** the agent and the user. Google's Agent Identity does exactly this when it acts through Auth Manager.

You cannot use one authority in place of the other. A common design error is to give broad permissions to the agent's own identity because "it needs to read everyone's tickets". The correct design uses delegation: the agent reads *this user's* tickets with *this user's* token. Delegation keeps the agent's own blast radius small. It also makes authorization decisions the problem of the resource, which already knows how to authorize users.

```mermaid
flowchart LR
    accTitle: The design error gives the agent a broad grant to read everyone's tickets, and delegation lets it read only this user's tickets.
    subgraph DEL ["delegation"]
        direction LR
        A2(["Agent"]) -- "this user's token" --> RS["the resource<br/>authorizes the user"]
        RS --> T2["this user's tickets"]
    end
    subgraph ERR ["the design error"]
        direction LR
        A1(["Agent"]) -- "a broad grant to<br/>its own identity" --> T1["everyone's tickets"]
    end
```

*The design error gives broad permissions to the agent's own identity, thus the agent can read everyone's tickets. With delegation, the agent sends this user's token. The resource authorizes the user, and the blast radius of the agent stays small.*

### 3.3 What "agent identity" should mean (and how GCP implements it)

A good agent identity has the properties in this table. Google Cloud's Agent Identity became generally available in 2026: Agent Identity from April, Auth Manager and its APIs from August (per the IAM release notes). Google designed it against this list, thus the list also gives you the product knowledge:

| Property | Why it matters | Google Cloud implementation |
|---|---|---|
| **Unique per agent, not shared** | Attribution and revocation | One SPIFFE ID for each deployed agent resource. By default, workloads do not share it. |
| **Strongly attested** | The runtime, not a config file, proves which agent makes the call | A per-agent X.509 certificate that the runtime provisions, 24-hour validity, auto-renewed |
| **No long-lived secrets** | Nothing to leak from a container or repo | You cannot generate service-account-style keys for agent identities |
| **Cannot be impersonated** | A compromised operator/SA cannot "become" the agent | Agent identities do not support impersonation |
| **Sender-constrained tokens** | A stolen token is useless outside the runtime | Access tokens are cryptographically bound to the certificate (mTLS). Across Agent Gateway, they are also bound with DPoP (RFC 9449), thus they are "double-bound" tokens. A default Google-managed Context-Aware Access policy rejects unbound use. |
| **Governable as a group** | Policy at fleet scale | `principalSet://…/attribute.platformContainer/aiplatform/projects/PROJECT_NUMBER` (all agents in a project), `…/attribute.platform/aiplatform` (all agents in the org) |
| **Usable in all policy types** | Same controls as any principal | IAM allow and deny policies, Principal Access Boundary policies, VPC-SC ingress/egress rules |

In September 2026, these runtimes supported Agent Identity: **Agent Runtime** (resource type `reasoningEngines`), **Gemini Enterprise**, and **Cloud Run** (`gcloud beta run deploy … --functional-type=agent --identity-type=agent-identity`, and MCP servers with `--functional-type=mcp-server`). Agent Runtime is the former Vertex AI Agent Engine. To deploy with the Python SDK, use `client.agent_engines.create(agent=AdkApp(agent), config={"identity_type": types.IdentityType.AGENT_IDENTITY, …})`. To deploy with ADK deploy, put `{"identity_type": "AGENT_IDENTITY"}` in `.agent_engine_config.json`. Inside the agent, Application Default Credentials transparently get the certificate-bound token from the metadata server. Thus `google.auth.default()` works with the agent identity, and you do nothing more.

From October to December 2026, Compute Engine and GKE joined this list (verify). The SDK call also has a newer name: `agentplatform.Client(…).runtimes.create(…)`. In `google-cloud-aiplatform` 2.13.0, the `vertexai.Client` form that this lab uses still works, but it gives a deprecation warning (verify).

> **New on Google Cloud (Compute Engine: gcloud flag GA, 2026-10-27).** From gcloud 591.0.0, `--identity-type=AGENT_IDENTITY` gives a Compute Engine instance an Agent Identity, but the IAM documentation still shows a Preview. On GKE, annotations on a Pod give the agent a SPIFFE ID with short-lived certificates. Agent Identity on GKE is GA from 2026-12-16 (GKE release notes). A new cluster needs GKE 1.37.3-gke.1094000 or later in the Rapid channel, or 1.37.2-gke.1803000 or later in the Regular and Extended channels. (verify)

Know these two things:

- **Migration from a service account to an agent identity creates a new principal with no inherited permissions.** Grant the roles (Policy Analyzer helps) before you change `--identity-type`. You cannot grant legacy bucket roles to agent identities.
- **The opt-out exists and is a red flag.** `GOOGLE_API_PREVENT_AGENT_TOKEN_SHARING_FOR_GCP_SERVICES=False` disables token binding. The documentation strongly discourages it. If you see this setting in the config of a deployment, that is a finding.

### 3.4 Where the older primitives still fit

Agent Identity does not replace the rest of Google Cloud IAM. You use them together:

- **Service accounts** stay the identity for non-agent infrastructure (build pipelines, the front-end, a Cloud SQL proxy). They are also the identity for Cloud Run MCP servers that select `--identity-type=service-account`.
- **Workload Identity Federation** brings external identities (GitHub Actions OIDC, AWS/Azure workloads, on-prem SPIFFE) into IAM through STS token exchange, without keys. Workload Identity Federation is the correct way for CI to deploy agents.
- **Short-lived impersonation** (`generateAccessToken`, `generateIdToken`) and **Credential Access Boundaries** (downscoped tokens, Cloud Storage only) let a broker issue narrowly scoped, short-lived credentials for one tool call.
- **IAM Conditions** (CEL on resource name, time, request attributes), **deny policies**, **Principal Access Boundary policies**, and **Org Policy custom constraints** set the "cannot exceed" envelope. The allow grants do not change that envelope.

### 3.5 Delegation mechanics (standards you should be able to draw)

![The STS exchanges the user's subject token and the agent's actor token for one delegated token that names both, and the MCP server verifies it.](delegation-token-exchange.svg)

*Read from left to right: the STS takes the two input tokens and issues one short-lived delegated token, the teal box. That token names the user in `sub` and the agent in `act`, has one audience and one scope, and stays bound to the agent's certificate. The MCP server examines `aud`, `scope` and `cnf`, and the lab's `TokenIssuer.exchange()` issues this token.*

- **RFC 8693 token exchange**: the standard way to show "agent A acts for user U". The STS takes the user's `subject_token` and the agent's `actor_token`. It issues a token whose `sub` is the user and whose `act` claim identifies the agent. That token is scoped to an `audience` and `scope`.

    Before it issues anything, the STS verifies both inputs. The subject token must have an audience that the STS serves. The actor token must authenticate the agent (with the agent's own credential, not a claim in the request).

    If the subject token carries `may_act` (§4.4), only the actor that it names can act for the user. Chains (`act.act`) show multi-hop delegation. Google's own STS uses this grant for Workload Identity Federation.

- **RFC 9449 DPoP**: on every request, the client proves that it has a private key, with a signed `DPoP` header (`htm`, `htu`, `iat`, `jti`, `ath`). The token carries `cnf.jkt`. A replayed bearer token without the key fails.
- **RFC 8705 mTLS-bound tokens**: the token carries `cnf.x5t#S256` (certificate thumbprint). The resource server makes sure that the TLS client certificate matches. This is what "certificate-bound" means for Agent Identity.
- **Credential Access Boundaries**: a downscoped Google access token, restricted to specific buckets/prefixes and permissions. It is the pattern for "give this tool call access to exactly one prefix for five minutes".
- **ID-JAG** (Identity Assertion JWT Authorization Grant), the grant behind Cross-App Access: the enterprise's identity provider decides which agent can reach which application for which user. The agent gets an ID-JAG from that provider with an RFC 8693 token exchange. Then it exchanges the ID-JAG for an access token at the authorization server of the application. The user sees no consent screen for each application. ID-JAG is a draft of the IETF OAuth working group (verify).

> **New on Google Cloud (Preview, 2026-10-27).** Google's STS can now do the delegation form of RFC 8693 in Workload Identity Federation. If a pool provider names actor providers (at most three), the STS accepts an `actor_token` and shows its claims under `act`. The date is that of the gcloud flag, and the IAM documentation (2026-12-16) gives the Preview stage. (verify)

Two more IETF drafts are near this subject. Transaction tokens carry the user and the context of the call inside one trust domain, after the first exchange. Their content does not change on the way. The WIMSE working group has a draft on agent identity that builds on workload identity and OAuth (`draft-ietf-wimse-aims`). Neither one is an RFC on 2026-12-27 (verify).

The reference implementation contains a small local STS. It does RFC 8693 exchange with an `act` claim, issues certificate-bound (`cnf.x5t#S256`) agent tokens, and verifies DPoP proofs. Thus you can *show* that a replay fails, in place of a description of the failure.

**In one sentence:** "Each agent gets its own SPIFFE identity with a runtime-attested certificate. Its tokens are bound to that certificate, thus a token theft does not help. Then I separate the agent's own authority from delegated authority. The agent's identity gets narrow infrastructure roles. Anything user-specific occurs with a user-delegated token that names both the user and the agent. Thus the resource authorizes the user, and the log shows both."

---

## 4. Authorization patterns

### 4.1 Four policy enforcement points

Design authorization as layers. Each layer fails closed, independently of the other layers:

1. **Resource layer (IAM).** This layer makes the final decision. Bind the agent principal (or principalSet) to the narrowest roles on the narrowest resources. Use IAM Conditions for time limits and resource-name constraints. Use deny policies and PAB policies for "never, regardless of allows".
2. **Runtime layer (ADK callbacks / plugin).** `before_tool_callback` sees the resolved tool name and arguments *before* execution. In this layer, you enforce tool allowlists, tiers (read/write/destructive), argument constraints, per-user scopes, budgets and human confirmation. If the callback returns a result, the runtime skips the tool. The reference implementation has a `SecurityPlugin` that does this for every agent in the runner.
3. **Network layer (Agent Gateway + VPC Service Controls).** The gateway is the single egress point for traffic from an agent to a tool or another agent. IAP enforces IAM per SPIFFE ID on resources registered in Agent Registry (unregistered destinations must have `iap.resources.egressViaIAP`). VPC-SC perimeters accept agent identities in ingress/egress rules. A perimeter can also use MCP attributes. The paragraphs after this list give the attributes and their limits.
4. **Model-side layer (Model Armor).** Model Armor screens prompts and responses (and, at the gateway, tool traffic). It looks for prompt injection/jailbreak, sensitive data, malicious URLs and RAI categories. Apply it as project **floor settings** plus per-request **templates**. The floor settings are a baseline that nobody can turn off. The request-level template takes precedence over the floor. The floor takes precedence over Gemini's built-in safety filters.

As the agent developer, you control the runtime layer most. The resource and network layers are the layers that still hold if your code is incorrect.

**MCP attributes in a perimeter.** The documentation page (last updated 2026-12-16) names `mcp.is_mcp`, `mcp.tool.is_read_only` and `request.auth.oauth.client_id`. You write them in a custom access level, for example `api.mcp.tool.is_read_only == true`, and an ingress rule names that level. The announcement of June 2026 named `mcp.toolName`, `mcp.method` and `mcp.tool.isReadOnly`, and the documentation does not list them.

The announcement gives this example: let an agent *read* from a Workspace MCP server, but deny `send_email`. The documentation has no perimeter attribute for a tool name or a method. It also says that a perimeter cannot control MCP servers that are not Google Cloud's. Its list of supported products has the Workspace MCP servers under "Google MCP servers", not under "Google Cloud MCP servers". Thus the documentation gives no perimeter rule and no IAM deny policy for the example (verify).

For a rule on the tool name, the documentation gives an IAM deny policy for Google Cloud MCP servers (`mcp.googleapis.com/tool.name`). For a server in Agent Registry, it gives a condition of a Unified Access Policy at Agent Gateway (§4.5). Test the rule in dry-run mode before you enforce it (verify).

The call from an enforcement point to a decision point has a standard shape. The AuthZEN Authorization API 1.0 of the OpenID Foundation defines the request and the response. Secondary sources say that it became final in January 2026 (verify).

![One tool call goes through Model Armor, the decision of SecurityPlugin, the broker, Agent Gateway and VPC-SC, and the resource server.](figures/tool-call-enforcement-points.svg)

*Read from the top: Model Armor screens the model call, then the tool call goes through the other three policy enforcement points of §4.1. The teal box is the runtime layer: `PolicyEngine.evaluate()` denies by default, asks for a confirmation, or permits. Then the broker narrows the credential to the call, the gateway and the perimeter check the destination, and IAM on the resource decides last.*

### 4.2 Tool tiers and deny-by-default

Classify every tool one time, in policy, not in prose:

- **READ**: no side effects (`get_ticket`, `search_docs`). The policy permits these tools by default for the agents bound to it. It still does a scope check on them.
- **WRITE**: reversible side effects (`add_comment`, `create_draft`). These tools must be on an explicit allowlist. When the agent acts for a user, these tools also need the user's scope.
- **DESTRUCTIVE / EXTERNAL**: irreversible, financial, or the action goes outside the trust boundary (`issue_refund`, `send_email`, `fetch_url`). These tools need human confirmation, unless the arguments are in a narrow, pre-approved argument envelope (for example, refund ≤ $50 on the caller's own order). A tool that takes a URL also needs an egress allowlist.

If the tool is unknown, the decision is **deny**. The policy engine evaluates the policy against a `ToolCallRequest`. That request carries the agent principal, the user, the authority mode, the tool, the arguments and the scopes. MCP tool annotations (`readOnlyHint`, `destructiveHint`) and VPC-SC's `mcp.tool.is_read_only` express the same tiers at the protocol and network layers. Keep them consistent.

### 4.3 Scoped credential per tool call

Do not let the agent hold one wide token. Use this pattern:

1. The agent authenticates to a **broker** (Auth Manager, or your own STS) with its own identity.
2. The broker returns a credential scoped to *this* tool. The credential has the correct audience (the MCP server's canonical URI). It has a minimal scope (`tickets:read`) and a short TTL. For delegated calls, it also has the user's identity, with the agent as actor.
3. The tool/resource server validates audience, scope, expiry and binding. It never accepts tokens that are for a different party.

Google's **Auth Manager** is that broker for outbound tools. It keeps API keys, 2-legged OAuth client credentials and end-user 3-legged OAuth tokens in a vault, as *auth providers* (`projects/P/locations/L/authProviders/NAME`). IAM controls the access to them (`roles/agentidentity.user` on the provider, granted to the agent principal).

From gcloud 593.0.0 (2026-11-10), an auth provider has two more types: Cross-App Access (the ID-JAG flow of §3.5) and Connector Reference. The check on 2026-12-27 found no documentation of their launch stage (verify).

In ADK, you register `GcpAuthProvider()` one time. Then you attach a `GcpAuthProviderScheme(name=…, scopes=[…])` to an `McpToolset` or an `AuthenticatedFunctionTool`. ADK gets the credential for each call and injects it. You can attribute every access to the agent's SPIFFE ID and, for 3LO, to the user.

> **New on Google Cloud (gcloud commands GA, 2026-07-21).** You can examine and revoke the authorizations of one user. `gcloud agent-identity access-summaries` shows the user, the workload, the auth provider, the scopes and the first and last access, and `auth-providers revoke-authorization` stops the access of one user. The agent supplies the user ID in this summary, and Google makes no check of it, thus authenticate the user first. (verify)

### 4.4 Human-in-the-loop, done right

Confirmation is a control only if the person sees **what will execute**, not what the model *says* that it will do. Show the tool name, the exact arguments, the authority (own, or on behalf of whom) and the policy reason. ADK supports this natively. A `FunctionTool(require_confirmation=True)` or `tool_context.request_confirmation(hint=…, payload=…)` pauses the tool and sends an `adk_request_confirmation` function call. The client renders it and replies with a `ToolConfirmation(confirmed=True)`. Log the approval with the approver's identity, because it is part of the delegation chain.

### 4.5 Bounding the envelope: deny, PAB, and org policy

- **IAM deny policies**: "principalSet of all agents in project X can never call `storage.objects.delete` or `iam.serviceAccounts.*`", even if an allow gets through by mistake.
- **Principal Access Boundary policies**: they limit which *resources* a set of principals can access at all. For example, agents in the sandbox folder can only reach resources in that folder.
- **Org Policy custom constraints**: for example, make `identity_type = AGENT_IDENTITY` mandatory on `reasoningEngines`, or make Cloud Run agent services use agent identity. Custom constraints for Agent Identity became GA in August 2026. The exact resource fields belong on your Verify list.

> **New on Google Cloud (Preview, 2026-11-02, IAM release notes).** One Unified Access Policy holds allow rules and deny rules, and an agent principal (`principal://agents.global…`) is valid in its rules. IAM examines it together with the IAM policies that you have now. In the Preview, one policy binds to at most five organizations, folders or projects, and each takes at most five policies (64 KB, 100 rules). A policy with only the permission `iap.googleapis.com/resources.egressViaIAP`, the kind that Agent Gateway uses, is GA from 2026-08-31 (platform release notes). (verify)
>
> Agent Gateway enforces these policies through IAP. A condition of a rule can name an MCP server of Agent Registry, a method, a tool or a tool annotation. For example, `destination.agent_registry.mcp_server.tool.annotations.read_only_hint` is the read-only hint of a tool. Thus this policy is the documented place for the rule "read-only tools only" on a registered MCP server. (verify)

**In one sentence:** "I put policy at four layers. IAM is on the resource. A callback in the runtime sees the actual tool call. The gateway/perimeter is on the network, and Model Armor is on the model boundary. I classify tools into read, write and destructive, thus the runtime can deny by default and make confirmation necessary where it is important. Each tool call gets a credential scoped to that call from a broker, never a wide token that the agent holds all the time."

---

## 5. Secrets and credential handling

**Rules that survive every architecture:**

1. **No secrets in prompts, instructions, tool descriptions, or session state.** The model can read the context window. Thus anyone who can inject into the context window can also read it. ADK's `tool_context.state` is session state. Treat it as semi-trusted. In production, never put raw refresh tokens there.
2. **Prefer no secret at all.** Agent Identity and Workload Identity Federation give you keyless auth to Google APIs and external providers. Where you can replace a stored secret with a runtime-attested identity, replace it.
3. **When a secret is unavoidable, keep it in a vault and give it out through a broker.** API keys and OAuth client secrets live in **Auth Manager** (agent-facing) or **Secret Manager** (infrastructure-facing). Each secret has IAM on it, a log of each access and a scheduled rotation. The agent's own principal gets `roles/secretmanager.secretAccessor` on exactly the secrets that it needs.
4. **Short-lived, audience-bound, sender-constrained.** The lifetime is minutes, not days. The token has one audience. Where the ecosystem supports it, the token is bound to the caller's certificate or DPoP key.
5. **Redact by default.** Structured logs go through a redactor. The code wraps secret values in types whose `repr` never prints them.

**The two paths for secrets (know this distinction well):**

- **Direct path**: ADK intercepts the tool call and asks Auth Manager for the credential. Then the agent process attaches the credential to the outbound request. This path is simple. But a compromised runtime or a successful injection can read the token from memory for its lifetime.
- **Gateway path**: Auth Manager encrypts the end-user credentials. Only **Agent Gateway** decrypts them, and it injects them into the egress request. The agent code never sees the raw credential. The blast-radius story is stronger. This path needs the gateway in the path, and registered destinations.

Neither path removes credential risk. They move it from a thousand config files into one well-defended box. Say this point aloud, because it is the honest description of the two paths.

**In one sentence:** "First, I design for no secrets, with agent identity and WIF. I keep all other secrets in a vault, in Auth Manager or Secret Manager, with per-secret IAM. The broker issues a credential for each call. Each credential is short-lived and bound to the caller. I also decide explicitly if the agent process can ever hold a raw user credential. If not, egress goes through Agent Gateway, which decrypts and injects at the edge."

---

## 6. Tool-call safety and prompt injection

### 6.1 The untrusted-content boundary

Everything that enters the context window from outside the developer's own instructions is data, not instructions. In operation, this means:

- **Screen on the way in and on the way out.** Use Model Armor (or an equivalent) on user prompts (injection/jailbreak, sensitive data, malicious URIs, RAI). Also use it on model responses (data leakage, malicious URIs). Set project **floor settings**. With them, Model Armor screens every Gemini call in the project, even if a developer forgets. Use per-request templates for stricter surfaces. Start in `INSPECT_ONLY` and review the findings. Then move sensitive surfaces to `INSPECT_AND_BLOCK`.
- **Tag provenance.** Wrap tool results before they reach the model, with the source, the trust level and a timestamp. Keep the tag in the audit record. Then you can trace a later bad decision to the content that caused it.
- **Sanitize tool output.** Remove control characters and known instruction patterns from untrusted sources. Never let the model interpret a tool result as a new system instruction.
- **Validate arguments structurally.** Use tool input schemas with tight types and enums. Refuse free-form URLs/SQL where a constrained form is sufficient. Enforce an **egress allowlist** for any tool that takes a URL, because SSRF and exfiltration are the same bug in an agent.

![The user's prompt and each tool result go through a check before the model reads them, and the answer goes through screen_response().](figures/untrusted-content-checks.svg)

*Untrusted text reaches the model by two paths: the user's prompt on the top row, and each tool result from the orange box. Model Armor screens the prompt on the way in and the response on the way out. The plugin sanitizes and tags each tool result on the left, and schemas and the egress allowlist constrain each tool call on the right.*

### 6.2 Code execution and sandboxes

Model-generated code runs with *no ambient credentials*. Google's Agent Sandbox (and Workspaces) exist for this purpose. If you must run code in a different location, run it under a separate, unprivileged identity. Do not give it the agent's metadata-server access, and set network egress to off by default. An "execute code" tool is DESTRUCTIVE-tier by definition.

The full build of this control is in [07-application-agent-framework/sandboxed-execution](../../../../07-application-agent-framework/sandboxed-execution/README.md). That topic has these parts:

- the isolation ladder from a process to gVisor and a microVM,
- the execution contract,
- an egress proxy that injects credentials that the sandbox never holds,
- the Kubernetes objects that enforce it.

### 6.3 Plan → check → act

For multi-step tasks, make the agent produce a plan. The plan is the list of tool calls that the agent intends to make. Send the plan through the same policy engine as a dry run. Only after that, execute the plan step by step, with enforcement at each step. Budgets (tokens, tool calls, spend) and loop detection are part of this layer, because cascading failures (ASI08) are usually unbounded loops with valid credentials.

On Google Cloud, a **Semantic Governance Policy** adds a related check at Agent Gateway (GA, 2026-12-11, platform release notes, verify). You write a rule in natural language, and the gateway compares the proposed tool call with the intent of the user. If a deterministic rule can state the limit, keep the deterministic rule.

**In one sentence:** "Prompt injection is a property of the medium, thus I do not rely on the model to resist it. I screen inputs and outputs with Model Armor floor settings. I tag and sanitize everything that comes back from tools, and I constrain arguments structurally. I put egress on an allowlist, and I keep destructive actions behind confirmation. If a hijacked model can only call read-only tools and a confirmation-gated refund, the injection is contained."

---

## 7. MCP and A2A security

### 7.1 MCP: the server is an OAuth 2.1 resource server

The MCP authorization specification (revision 2025-11-25) sets the roles. The **MCP client** is an OAuth 2.1 client, the **MCP server** is a **resource server**, and an **authorization server** issues tokens. The 2026-07-28 revision keeps the same model. It deprecates Dynamic Client Registration, and recommends Client ID Metadata Documents in its place. On 2026-12-27, it is still the newest dated revision (verify). Know these requirements well, so that you can say them from memory:

- Servers **MUST** implement **Protected Resource Metadata** (RFC 9728) and advertise it. They use `WWW-Authenticate: Bearer resource_metadata="…"` on 401 and/or `/.well-known/oauth-protected-resource[/path]`. Clients find the authorization server from it (RFC 8414 or OIDC discovery).
- Clients **MUST** use **PKCE (S256)**. If the AS metadata does not have `code_challenge_methods_supported`, they **MUST** refuse to continue.
- Clients **MUST** send the **`resource` parameter** (RFC 8707) in both authorization and token requests. Its value is the canonical URI of the MCP server. Servers **MUST** validate that the authorization server issued the tokens *for them* (audience).
- **No token passthrough.** A server must not accept tokens issued for other resources. It must not forward the token that it got to upstream APIs. If it calls upstream, it is a separate OAuth client with a separate token. This is the confused-deputy guard.
- Tokens go in `Authorization: Bearer`, never in query strings. A `403 insufficient_scope` with a `scope` challenge starts step-up authorization. Redirect URIs are localhost or HTTPS. Access tokens are short-lived. Public clients use refresh-token rotation.

```mermaid
sequenceDiagram
    accTitle: The MCP client gets a 401, reads the Protected Resource Metadata, gets a token from the authorization server and calls the MCP server again.
    participant AS as authorization<br/>server
    participant C as MCP client
    participant S as MCP server
    C->>S: request without a token
    S-->>C: 401 and resource_metadata
    C->>S: GET /.well-known/oauth-protected-resource
    S-->>C: metadata names the authorization server
    C->>AS: PKCE S256 and the resource parameter
    AS-->>C: access token, audience = MCP server
    C->>S: Authorization: Bearer token
    Note over S: validates the audience,<br/>no token passthrough
```

*Read from the top: a 401 points the MCP client to the Protected Resource Metadata, and the metadata names the authorization server. One arrow to the authorization server stands for the authorization and token requests, which carry PKCE and the `resource` parameter. The MCP server accepts only a token whose audience is the server itself, and it never forwards that token.*

The reference MCP server implements exactly this with the native auth of the `mcp` SDK (`TokenVerifier`, `AuthSettings(resource_server_url=…, required_scopes=…)`). It maps scopes to tools (`tickets:read` and `tickets:write`) and publishes `readOnlyHint`/`destructiveHint` annotations. As an option, it also enforces DPoP.

The dated revisions of the MCP specification do not mention DPoP. An experimental extension, the *DPoP Profile for MCP*, went into the extension repository of MCP on 2026-12-01 (verify). With it, a server refuses a proof whose `iat` is more than 5 minutes from the current time, before or after. The reference server uses the same window (300 s). In the profile, a record of the `jti` values is optional. The reference server always keeps that record.

Two stable MCP extensions give other ways to get the token (revision 2026-07-28, verify):

- **OAuth Client Credentials**, for an agent with no user. The agent authenticates with a signed JWT (`private_key_jwt`, the recommended form) or with a client secret.
- **Enterprise-Managed Authorization**, for an employee's agent. The enterprise approves the access, not each user. Its identity provider issues an ID-JAG (§3.5), and only the ID-JAG crosses to the domain of the MCP server. The authorization server of that domain exchanges it for an access token whose audience is the MCP server.

An experimental extension of 2026-12-04 is for a workload that acts as itself. The workload shows a signed JWT (`typ: oauth-wag+jwt`) that it gets through its identity provider. It needs no client registration and no `client_id` (verify).

On Google Cloud, you can host an MCP server on Cloud Run with `--functional-type=mcp-server`. This deployment registers the server in **Agent Registry**. Agents reach it through **Agent Gateway**. There, IAP enforces IAM on the registered MCP server resource, and a VPC-SC perimeter can use MCP attributes such as `mcp.tool.is_read_only` (limits in §4.1, verify). ADK uses Google-hosted MCP endpoints (for example, BigQuery's) through `McpToolset` with a `GcpAuthProviderScheme`. Thus Auth Manager is the broker for the user's 3-legged token.

> **New on Google Cloud (GA, announced 2026-11-24).** Google runs remote MCP servers for Gmail, Drive, Docs, Sheets, Slides, Calendar, Chat and Tasks, with permission checks, DLP checks and user confirmations. They refuse OAuth clients that are not agent clients, thus an agent needs its own OAuth client ID. AI agents must use these servers or the Workspace CLI in place of the Workspace REST APIs, and technical enforcement starts on 2027-02-01. (verify)

### 7.2 A2A: identity between agents

The A2A protocol (v1.0) puts authentication in the **Agent Card**. The card has `securitySchemes` (API key, HTTP bearer, OAuth 2, OpenID Connect, mutual TLS) and `security` requirements per skill. An **authenticated extended card** can expose more skills. A task can enter `TASK_STATE_AUTH_REQUIRED` to ask for credentials during the task. All bindings (JSON-RPC, gRPC, HTTP+JSON) need TLS. Cards can be **signed** (`AgentCardSignature`, JWS), thus a client can verify the signature and know that nobody tampered with the card.

Design rules for multi-agent systems:

- Every hop is a new authorization decision. Sub-agent B validates the token that it gets (issuer, audience = B, scope). If B must make more calls, it exchanges the token. It never forwards the token.
- The delegation chain is explicit (`act` claims or equivalent), and every hop logs it. The user's consent propagates. The agent's own authority does not silently increase.
- Cards and registries are the supply-chain control. Call only agents whose cards are registered (Agent Registry) and, ideally, signed.
- Put budget and depth limits on agent-to-agent recursion.

**In one sentence:** "An MCP server is only an OAuth 2.1 resource server. It publishes protected-resource metadata, and the client uses PKCE and the resource parameter. The server validates audience and never passes tokens through. For A2A, the card declares the security schemes, and every hop authorizes again. Agents exchange the delegation, and do not forward it. On Google Cloud, I put Agent Gateway in the path, thus IAM and VPC-SC can enforce this per tool."

---

## 8. Data boundaries, network, and tenancy

- **Perimeters.** Put the Agent Platform, the MCP servers, Secret Manager, the Agent Identity services (`agentidentity.googleapis.com`, `agentidentitycredentials.googleapis.com`), and the data stores in a VPC-SC perimeter. Use ingress/egress rules with agent principals. Route Google APIs through the restricted VIP. When you include Agent Platform in a perimeter, the perimeter automatically blocks the agents' public-internet access. You want this behavior by default. Add explicit egress for the few destinations that are legitimate.
- **Private connectivity.** Agent Runtime supports PSC-interface network attachments and DNS peering for private tool endpoints. Cloud Run MCP servers must use internal ingress and IAM invoker bindings for the agent principal. By default, a destination behind Agent Gateway needs a publicly trusted certificate. An *agent connectivity template* gives the gateway egress into your VPC, DNS peering and a trust config with your own CA. Terraform has all three from provider 8.5.0 (verify). VPC-SC supports only a gateway that you created after 2026-09-08 and that uses such a template in `ALL_TRAFFIC` egress mode (platform release notes, 2026-09-09).
- **Encryption and residency.** Use CMEK on Agent Engine (`encryption_spec.kms_key_name`), Secret Manager, logs and data stores. Select regions deliberately. Model Armor's Vertex integration and Agent Identity have region lists. The residency of the Auth Manager vault is not the same in all regions. For any regulated workload, put the residency of the Auth Manager vault on the Verify list.
- **Tenancy.** Decide the isolation unit. One option is per-tenant agent deployments (strongest, most cost). The other option is shared agents with per-user delegation and per-tenant memory/session partitions. Sessions and Memory Bank must use the user/tenant as the key, and must never be searchable across tenants. RAG retrieval must be ACL-aware. That is, it runs under the user's delegated identity, or it filters by the user's entitlements *before* content reaches the model.
- **Logs are data too.** Prompts and tool results often contain PII. Apply Sensitive Data Protection to what you log, and restrict log-bucket access.

**In one sentence:** "The network is the safety net for when IAM and code are incorrect. The agents live in a VPC-SC perimeter that cuts public egress by default. Agents reach tools privately through the gateway. The user's identity partitions each tenant's sessions, memory and retrieval. The partition does not depend on a hope that the model behaves."

---

## 9. Observability, audit, and governance

The minimum viable audit for an agent action is a single structured event. The event has these fields:

- trace ID,
- invocation ID,
- user (if delegated),
- agent SPIFFE ID,
- authority mode,
- tool,
- argument hash (or redacted arguments),
- policy decision and reasons,
- approver (if confirmed),
- result hash,
- latency,
- the provenance tags of the inputs that led to this action.

Write the event from the runtime layer (the plugin). Then the event exists even when the tool fails.

On Google Cloud, this event joins native signals:

- Cloud Audit Logs (with both identities for delegated actions),
- **Agent Observability**, with traces of reasoning and tool calls,
- **Agent Gateway** telemetry to Cloud Logging/Trace,
- **Agent Anomaly Detection**. A Google post of 2026-12-10 announces general availability, but the documentation page (last updated 2026-12-23) still shows a Preview for approved users (verify).
- **Agent Platform Threat Detection** (the former Agent Engine Threat Detection, Preview, verify),
- the **Agent Security Dashboard** in Security Command Center (asset discovery, agent-model relationships, vulnerabilities).

Propagate `traceparent` through MCP `_meta` and A2A calls. Then one trace goes from the user to the agent to the tool.

The governance loop has these steps, in this order:

1. **register**: Agent Registry as the inventory and allowlist,
2. **permit**: IAM/PAB/VPC-SC on principals and principalSets,
3. **observe**: audit + anomaly detection,
4. **revoke**: a deny policy or a perimeter rule removes the reach of an agent instantly, with no new deployment,
5. **evaluate**: Agent Evaluation/Simulation and red-team suites run against every release, with injection corpora.

Treat instructions, tool lists and policies as versioned artifacts with review.

**In one sentence:** "I want every tool call to leave one event. That event shows who asked, which agent acted, under whose authority, what exactly ran, who approved it, and why the policy permitted it. Then I send that event into anomaly detection. I keep a one-line kill switch: a deny policy on the agent's principal."

---

## 10. GCP mapping and the reference architecture

![The user reaches the agent on Agent Runtime through the front-end, and the agent reaches MCP servers, peer agents and APIs through Agent Gateway.](reference-architecture.svg)

*Solid arrows are request paths with the credential that crosses each boundary, and dashed arrows are audit and consent flows. Three PEPs are on the request path: the runtime in the teal box, the network at Agent Gateway, and the model at Model Armor. The fourth PEP, IAM on the destination resource, is in the governance plane at the top.*

| Primer concept | Google Cloud control | Stage (2026-12-27, verify) | In this repository |
|---|---|---|---|
| Agent as first-class principal (§3.3) | Agent Identity (SPIFFE, cert-bound tokens) | Agent Runtime: GA, April 2026. Cloud Run: Preview (Cloud Run release notes, 2026-09-01), beta gcloud flags. | `agentsec.identity.AgentIdentity`, `certs.py`, Terraform `reasoning_engine.tf` (`identity_type = "AGENT_IDENTITY"`), `infra/scripts/deploy_mcp_cloud_run.sh` |
| Agent identity on a runtime that you operate (§3.3) | Agent Identity on Compute Engine and on GKE | Compute Engine: gcloud flag GA, 2026-10-27, Preview in the documentation. GKE: GA, 2026-12-16 (GKE release notes). | not in a lab |
| Own or delegated authority (§3.2) | ADC for own, Auth Manager 3LO for delegated, dual-identity audit logs | Auth Manager: GA, 2026-08-22 (IAM release notes). | `identity/delegation.py`, `identity/auth_manager.py` (`LocalAuthManager`, which works with ADK `GcpAuthProvider`) |
| `act` and `may_act` (§3.5) | Actor tokens in Workload Identity Federation, with an optional CEL condition on the actor | Preview (IAM documentation, 2026-12-16). In gcloud from 2026-10-27 | `identity/delegation.py` shows the same exchange with the local STS |
| Consent by the enterprise, not by each user (§3.5, §4.3) | Cross-App Access providers in Auth Manager (ID-JAG) | In gcloud 593.0.0 (2026-11-10), launch stage unknown | not in a lab |
| Scoped credential per call (§4.3) | Auth Manager providers + IAM, STS/impersonation, Credential Access Boundaries | Auth Manager: GA, 2026-08-22 (IAM release notes). STS, impersonation and boundaries: older features, no second check. | `identity/tokens.py` (RFC 8693 exchange, DPoP), `identity/downscope.py` |
| Runtime PEP (§4.1) | ADK plugin callbacks | In ADK 2.17.1 (2026-12-17). | `policy/engine.py`, `policy/adk_plugin.py`, `policies/*.yaml` |
| Human confirmation (§4.4) | ADK tool confirmation | In ADK 2.17.1 (2026-12-17). | `agents/tools.py`, `runtime.py` |
| Model-side screening (§6.1) | Model Armor templates + floor settings | On Agent Gateway: GA, 2026-06-24 (Model Armor release notes). From gcloud 593.0.0 (2026-11-10), a policy can select a filter version. | `guardrails/screening.py` (`LocalScreener` / `ModelArmorScreener`), Terraform `model_armor.tf` |
| Untrusted content boundary (§6.1) | Model Armor at gateway, provenance | On Agent Gateway: GA, 2026-06-24 (Model Armor release notes). | `guardrails/sanitize.py` |
| Secrets (§5) | Auth Manager, Secret Manager, no SA keys | Auth Manager: GA, 2026-08-22 (IAM release notes). Secret Manager: no second check. | `secrets/store.py`, Terraform `secrets.tf`, `auth_provider.tf` |
| MCP as resource server (§7.1) | Cloud Run MCP server + Agent Registry + IAP | Cloud Run: beta gcloud flags, 2026-09-01. Agent Registry: v1 API, its skills GA, 2026-11-06 (Agent Registry release notes, standalone skills). | `mcp/server.py`, `mcp/client.py`, Terraform `agent_registry.tf`, `cloudrun_mcp.tf` |
| Tools that Google hosts (§7.1) | Workspace MCP servers, and MCP servers for Cloud Run, AlloyDB, Bigtable, Cloud SQL, Firestore and Spanner | Workspace: GA, announced 2026-11-24. The others: GA, April 2026. | not in a lab |
| Gateway and perimeter (§4.1, §8) | Agent Gateway, VPC-SC with agent principals and `mcp.*` attributes | Gateway egress: GA, 2026-06-18 (platform release notes). Gateway on GKE: Preview, 2026-11-12 (GKE release notes). VPC-SC with agent principals: GA, 2026-06-29 (VPC Service Controls release notes). Its MCP conditions: the documentation (2026-12-16) names `mcp.is_mcp`, `mcp.tool.is_read_only` and `request.auth.oauth.client_id`. The announcement of 2026-06-27 named other attributes (§4.1, verify). | Terraform `agent_gateway.tf`, `vpc_sc.tf` (opt-in), `infra/scripts/vpc_sc_mcp_rule.yaml` |
| Private destinations (§8) | Agent connectivity templates of Agent Gateway | Terraform provider 8.4.0 (2026-09-22), private CA from 8.5.0 (2026-09-29) | not in a lab |
| Envelope (§4.5) | Deny policies, PAB, custom constraints | IAM allow and deny for agents: GA, May 2026. PAB: Preview on 2026-05-06, no newer source. Custom constraints: GA, 2026-08-14 (IAM release notes). | Terraform `iam.tf`, `org_policy.tf` (opt-in) |
| Allow and deny in one policy (§4.5) | Unified Access Policies | Preview, 2026-11-02 (IAM release notes) | not in a lab |
| Audit and observability (§9) | Cloud Audit Logs, sinks, Agent Observability | Anomaly Detection: a Google post of 2026-12-10 announces GA, but the documentation page (2026-12-23) still shows a Preview for approved users (verify). Audit logs and Observability: no second check. | `audit/log.py`, Terraform `logging.tf` |
| A2A (§7.2) | Agent Card securitySchemes, signatures | A2A specification v1.0.1 (2026-05-26). | `a2a/card.py`, `a2a/auth.py` |

Where a cell names release notes or a documentation page, the check of 2026-12-27 read that page on `docs.cloud.google.com`. Two points stay open: the stage of Agent Anomaly Detection, and the names of the MCP attributes of a perimeter (§4.1).

Three decisions are yours in this layer:

- **The runtime.** Agent Identity gives a SPIFFE principal on each runtime. Thus the IAM policy names an agent principal on each of them. Compare the stage of Agent Identity on each runtime before you select one.
- **Who approves the access to a tool.** With 3-legged OAuth, each user gives consent. With Cross-App Access, the identity provider of the enterprise decides, and the user sees no consent screen for each tool.
- **How private destinations connect.** The default gateway needs a publicly trusted certificate at each destination. For a private CA or a private network, use a connectivity template.

Checked 2026-12-27 (verify).

---

## 11. Design drills

### 11.1 System-design prompts (talk through, 20 minutes each)

1. *"A bank wants a support agent that can read a customer's transactions and issue refunds up to $200. Design the identity and authorization model."* A strong design covers:
    - user authentication and delegated authority for reads,
    - agent identity with minimal own roles,
    - refund as DESTRUCTIVE, with an argument envelope and confirmation above a threshold,
    - audit with both identities,
    - kill switch,
    - Model Armor floor.
2. *"We have 40 agents built by different teams calling 15 MCP servers. How do we govern this?"* A strong design covers:
    - Agent Registry as inventory,
    - principalSet-level policies,
    - Agent Gateway as the chokepoint, with IAP/IAM per SPIFFE ID,
    - VPC-SC `mcp.*` conditions,
    - per-server scopes,
    - deny policies for the never-list,
    - SCC dashboard.
3. *"An agent needs to call Jira and GitHub on behalf of employees."* A strong design covers:
    - Auth Manager 3LO providers per SaaS,
    - consent flow (`adk_request_credential`),
    - scopes minimized,
    - the choice between the direct path and the gateway path for secrets,
    - revocation when an employee leaves.
4. *"Our RAG agent leaked another tenant's document."* A strong design covers:
    - ACL-aware retrieval under the user's identity,
    - tenant-partitioned indexes and memory,
    - provenance,
    - tests.
5. *"How would you migrate a service-account-based agent to Agent Identity?"* A strong design covers:
    - new principal, no inherited permissions,
    - Policy Analyzer,
    - roles granted in advance,
    - `--no-traffic` revision,
    - a check that the tokens are cert-bound,
    - removal of SA keys.

### 11.2 Code-evaluation drills (spot the bug)

The practice notebooks (`notebooks/*_practice.ipynb`) include deliberately flawed snippets. Find the bug in each of these:

- a tool that forwards the inbound bearer token upstream (token passthrough),
- a verifier that examines the signature but not `aud`,
- a policy engine that permits unknown tools,
- a confirmation UI that shows the model's summary in place of the actual arguments,
- a secret stored in `tool_context.state`,
- an egress check that matches a substring in place of the parsed host,
- a DPoP verifier that does not keep a record of `jti` values to stop replays,
- a `principalSet` matcher that matches a prefix on the incorrect segment.

### 11.3 Trade-offs you should be ready to argue

- Per-agent identity against shared identity: attribution and revocation against operational overhead.
- Direct credential path against gateway path: simplicity against a runtime that never holds user secrets.
- Confirmation friction against argument envelopes: safety against user experience.
- `INSPECT_ONLY` against `INSPECT_AND_BLOCK`: visibility first, then enforcement, and the cost of false positives.
- Sandboxed execution against capability: what an "analysis" agent loses when it cannot reach the network.

---

## 12. Glossary (fast recall)

- **Agent Identity**: Google Cloud's SPIFFE-based, certificate-bound identity for agents.
- **Auth Manager**: Google's vault/broker for the outbound credentials of agents (API key, 2LO, 3LO).
- **Agent Gateway**: the network chokepoint for agent ingress/egress, with mTLS, DPoP, IAP/IAM, Model Armor.
- **Agent Registry**: the inventory of agents, MCP servers and endpoints. It is the allowlist that the gateway enforces.
- **Model Armor**: prompt/response screening (injection, sensitive data, malicious URI, RAI).
- **PEP**: policy enforcement point.
- **PRM**: OAuth Protected Resource Metadata (RFC 9728).
- **Resource indicator**: the RFC 8707 `resource` parameter, which binds a token to an audience.
- **DPoP**: RFC 9449 proof-of-possession header.
- **cnf**: the confirmation claim, which binds a token to a key/cert.
- **RFC 8693**: OAuth token exchange, with the `act` claim for delegation.
- **CIMD**: Client ID Metadata Documents (URL as `client_id`).
- **PAB**: Principal Access Boundary policy.
- **VPC-SC**: VPC Service Controls perimeter.
- **CAB**: Credential Access Boundary (downscoped token).
- **WIF**: Workload Identity Federation.
- **ID-JAG**: Identity Assertion JWT Authorization Grant (Cross-App Access). The enterprise identity provider issues it.

---

## 13. Verify list (re-check before relying on it)

The items are from 5 September 2026. The second check, on 27 December 2026, used gcloud 594.0.0, the Terraform provider 8.12.0, ADK 2.17.1, the MCP repositories and Google Cloud blog posts. The documentation site was not reachable at first. Later on that day, the check read the release notes and the documentation pages of `docs.cloud.google.com` that its facts name. It did not read the other pages of that documentation. The Preview of Agent Platform Threat Detection (§9) is from its overview page (2026-12-10) and from the release notes of Security Command Center (2025-11-17).

- The GA/preview status and any renames of: Agent Identity, Auth Manager, Agent Gateway, Agent Registry, Agent Sandbox, Agent Anomaly/Threat Detection, IAP for agents. The table in §10 has the stages of 2026-12-27.
- The exact `gcloud` syntax for `agent-identity auth-providers create` and `run deploy --functional-type/--identity-type`. On gcloud 594.0.0, the first command is GA and the second needs `gcloud beta`.
- Terraform provider support for `google_agent_identity_auth_provider`, `google_agent_registry_service`, `google_iap_agent_registry_mcp_server_iam_member`, `google_network_services_agent_gateway`, `google_vertex_ai_reasoning_engine.spec.identity_type` (present in provider 8.1.0 when the author wrote this primer). Later versions add `google_cloud_run_v2_service.template.workload_identity_config` (8.4.0), its `functional_type` (Beta, in `google-beta`) and `google_agent_identity_auth_provider_iam_member` (8.9.0).
- The availability and syntax of the VPC-SC MCP attributes. The documentation page (last updated 2026-12-16) names `mcp.is_mcp`, `mcp.tool.is_read_only` and `request.auth.oauth.client_id`, in a custom access level. The announcement named `mcp.toolName`, `mcp.method` and `mcp.tool.isReadOnly`, and the documentation does not list them (§4.1).
- The regions and the file/PDF limitations of the Model Armor and Vertex integration. The enforcement modes of floor settings.
- The current MCP spec revision in force (2025-11-25 or 2026-07-28), and if the ADK/`mcp` SDK versions that you cite support it. The DCR deprecation. On 2026-12-27:
    - The newest dated revision is 2026-07-28. The release cycle gives March 2027 for the next one.
    - The `mcp` SDK is at 2.4.1 (2026-12-23), and this lab uses 1.x. ADK 2.8 accepted only `mcp` 1.x. ADK 2.9.0 (2026-09-10) and later accept 1.x and 2.x.
    - The MCP draft makes revision -03 of the Client ID Metadata Documents draft mandatory. The 2026-07-28 revision links revision -00.
    - MCP cites draft -13 of OAuth 2.1. The newest draft is -18, and OAuth 2.1 is not an RFC.
- The DPoP Profile for MCP and the workload identity extension: experimental, and not in a dated revision.
- The two extra provider types of Auth Manager, and the client libraries that support actor tokens. The IAM documentation (2026-12-16) names only the Google Auth Library for Java.
- The ADK version. ADK 2.12.0 (2026-10-13) stops a leak of OAuth 2.0 secrets through the `/run` endpoints. ADK 2.17.0 (2026-12-15) makes sure that the OAuth `state` is correct when a session resumes. Thus a custom client that returns an access token or a bare authorization code must also send `oauth2.state`.
- The A2A version pinned by the a2a-sdk release that you cite (v1.0 spec when the author wrote this primer). The specification is at v1.0.1 (2026-05-26), and `a2a-sdk` is at 1.4.1 (2026-12-08).
- The text of the OWASP Agentic Top 10 (2026 edition, published December 2025).
- Auth Manager regional/data-residency notes and pricing.
