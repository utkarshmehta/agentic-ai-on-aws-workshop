# Agentic AI: from brain to hands to loop

A small, live-coding workshop for ITM Gwalior, December 2026. Each numbered folder adds one idea to the same campus-helpdesk question:

> Am I eligible for next week's placement drive?

The examples use the [Strands Agents SDK](https://strandsagents.com/) with Amazon Bedrock and Amazon Ergo 1.0 by default. You can also use Ollama and a local model; no AWS account is needed for that path.

## What each step teaches

| Folder | New idea | What the agent can do |
| --- | --- | --- |
| `01_brain` | Brain: a Bedrock (or local Ollama) model | Answer from the prompt only; it has no student record |
| `02_hands` | Hands: one tool | Look up the student's record, but not the placement policy |
| `03_loop` | Loop: tools used as needed | Decide whether to look up the record and policy, then answer |
| `04_team` | Team: an orchestrator and four workers | Route requests through Records, Policy, Eligibility, and Communication |

`05_cloud` takes the same team to Amazon Bedrock AgentCore Runtime. It adds a DynamoDB state store, an exam-malpractice guardrail, and AWS tracing; it is a live AWS demo, not required for steps 1 to 4.

## Fictional example data

Every record, rule, and policy in this repository is invented for teaching. It contains no real ITM Gwalior data, real student names, or real college policies.

| Sample ID | First name | Branch | Year | Attendance | CGPA | Active backlogs |
| --- | --- | --- | --- | ---: | ---: | ---: |
| `STU-1047` | Aarav | Computer Science | 3rd | 86% | 7.4 | 0 |
| `STU-2083` | Asha | Computer Science | 2nd | 81% | 6.8 | 0 |
| `STU-3112` | Rohan | Electronics | 4th | 74% | 7.0 | 0 |
| `STU-5259` | Meera | Information Technology | 3rd | 91% | 8.2 | 1 |
| `STU-6721` | Kabir | Mechanical Engineering | 4th | 72% | 7.6 | 0 |

The fictional placement policy requires CGPA 7.0 or higher and no active backlogs, with registration by Friday at 5 pm. So `STU-1047` meets the listed placement criteria, `STU-2083` is below the CGPA threshold, and `STU-5259` has an active backlog. The academics policy has a 75% exam-attendance minimum, so `STU-6721` does not meet that example rule. The hostel policy includes invented room-allocation and deposit-refund rules.

## Setup

You need Python 3.10 or newer and [uv](https://docs.astral.sh/uv/). From the repository folder, install the pinned project dependencies once:

```powershell
uv sync
```

## Run with Amazon Bedrock (default)

The default provider is Bedrock. Configure AWS credentials outside this repository (for example, with `aws configure sso` for an account that uses IAM Identity Center, or an approved AWS CLI profile) and make sure that account can invoke the selected model in `us-east-1`. You can check which account the CLI is using with `aws sts get-caller-identity`. The Strands Bedrock provider uses the normal AWS credential chain; do not put access keys in source files or commit credential files.

The default model ID is `us.amazon.ergo-1.0`, Amazon's inference profile for Ergo 1.0. It is available through Bedrock Converse and was tested with the workshop steps in this repository. Read the [Ergo 1.0 model card](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-ergo-1-0.html). The US inference profile is listed at $1.10 per million input tokens and $3.30 per million output tokens; actual cost depends on token use, and prices can change.

### Switching to Claude

To use a Claude model, first submit Anthropic's Bedrock use-case details form for the account, wait for access to become available, and confirm the account can invoke the chosen model. Then set `BEDROCK_MODEL_ID` in the current terminal. For example, Claude Haiku 4.5:

PowerShell:

```powershell
$env:BEDROCK_MODEL_ID = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
```

Bash:

```bash
export BEDROCK_MODEL_ID=us.anthropic.claude-haiku-4-5-20251001-v1:0
```

This only overrides the model in the current shell; the project default remains Ergo. Anthropic access is account-dependent, and some Claude model IDs may be unavailable even after submitting the form.

### Amazon Nova

Nova models may be available without Anthropic's form, but access depends on the AWS account. In earlier live checks, Nova Pro did not reliably follow the Step 4 team routes, so Ergo remains the verified default for this workshop. To try a Nova model, set `BEDROCK_MODEL_ID` to a model your account can invoke.

Run one step at a time. Each defaults to `STU-1047` and the placement question:

```powershell
uv run python 01_brain/main.py
uv run python 02_hands/main.py
uv run python 03_loop/main.py
```

Every step also accepts `--student-id` and `--question`:

```powershell
uv run python 03_loop/main.py --student-id STU-2083
uv run python 03_loop/main.py --student-id STU-6721 --question "Can I sit for exams with 72% attendance?"
```

Each run prints the question and student ID first, then a line for every tool call and what it returned, followed by the model's answer. Step 1 has no tools, so it cannot look up the record or policy. Step 2 has the record tool but no policy tool. Step 3 exposes both tools; the agent decides when to use them.

Open each `main.py` to see the `Agent` being built and called. The agent setup differs only by its `tools=[...]` line; each file imports only the tools it uses, and step 1 imports none. `demo.py` only parses the optional arguments, prints the question and ID, and adds the ID to the user's message. The tool docstrings tell the model when a tool is useful and what it returns; no system prompt scripts the tool order or a final sentence.

For models that support it, the project sets temperature to 0.0. Ergo does not accept a temperature field, so the configuration omits it for Ergo. Generated answers can still vary.

Bedrock streams each reply. If a reply stops arriving for 20 seconds, or its connection drops, `src/campus_helpdesk/config.py` asks Bedrock for it again, up to three times. On a home connection one night in December 2026, about one model call in 40 stalled this way; without the retry, each stall held the run for two minutes or more.

The captured console output from the seven verified Ergo runs is in [`sample-output`](sample-output/): `01_brain.txt`, `02_hands.txt`, `03_loop_stu-1047.txt`, `03_loop_stu-5259.txt`, `04_team_placement.txt`, `04_team_hostel.txt`, and `04_team_calculation.txt`.

For example, the step 3 trace includes:

```text
Question: Am I eligible for next week's placement drive?
Student ID: STU-1047

Tool call: get_student_record(student_id='STU-1047')
Tool result: Aarav is in 3rd year of Computer Science; attendance: 86%; CGPA: 7.4; active backlogs: 0.

Tool call: search_policies(query='placement drive eligibility')
Tool result: placement.md:
# Placement drive
- Minimum CGPA: 7.0.
- Students must have no active backlogs.
- Register by Friday at 5 pm.
- If a record is incomplete, ask the placement desk before registering.

Final answer:
<model-generated answer; wording varies>
```

## Step 4: team

The Orchestrator is a Strands Agent. Its only tools are the four workers, and its system prompt tells it how to route without answering the student. The four workers are:

- **Records** has only the student-record tool.
- **Policy** has only a rulebook-search tool; it searches placement, academics, and hostel files in parallel threads and merges matching rules.
- **Eligibility** applies the retrieved placement rule to the record.
- **Communication** writes the final reply.

All workers share the configured model and read/write one in-memory request record. Each update includes the version it read. If updates race, a stale write is rejected, the worker re-reads current state, and it retries up to three times with a labelled conflict message instead of overwriting newer state. Worker calls run sequentially within a request. This is the DBMS connection: optimistic locking now, with a small interface that can later use DynamoDB conditional writes. The OS connection is the Policy worker's three parallel rulebook-search threads. The team uses the same Bedrock/Ollama settings as the earlier steps.

The Orchestrator's own response is never shown to the student. Requesting Communication runs it immediately and ends routing; if the Orchestrator stops without requesting it, the program calls Communication as a safety net. A worker is run at most once per request; repeated requests return its saved result. Each tool-using worker is limited to three tool calls, and a request is limited to eight worker calls. Reaching a worker's tool-call limit stops only that worker, preserves any evidence it collected, and lets the Orchestrator continue. Reaching the request-wide worker-call limit ends routing. In either case, Communication replies using the evidence already in shared state, and a labelled message identifies the limit. Policy evidence accumulates distinct rulebooks found by repeated searches. The displayed reply is read from shared state, and the route summary records the workers that actually ran.

Run one request at a time:

```powershell
uv run python 04_team/main.py --question "Am I eligible for next week's placement drive?"
uv run python 04_team/main.py --question "What is the hostel fee refund rule?"
uv run python 04_team/main.py --question "I scored 24/30, 26/30 and 18/20. What is my percentage?"
```

These requests are expected to take the routes `Orchestrator -> Records -> Policy -> Eligibility -> Communication`, `Orchestrator -> Policy -> Communication`, and `Orchestrator -> Communication`. The percentage example totals 68 out of 80 points, or 85%. The Orchestrator is model-driven, so actual routes can differ; each run prints the workers that really ran. Agent output is labelled and ANSI-colored so the room can follow who produced it.

In live runs with Amazon Nova Pro, it handled steps 1 to 3 but was unreliable for step 4: it skipped Eligibility and invented a final-year placement rule, and sent a hostel rule-only question through Records and Eligibility. Communication now receives only the question and raw shared evidence, will not decide eligibility without an Eligibility result, and removes `<thinking>...</thinking>` blocks from displayed worker text. Use the route check to evaluate the configured model before the workshop.

Run the model-backed route check during a dry run to compare all three actual routes with the expected routes:

```powershell
uv run python 04_team/check_routes.py
```

It reports `MATCH` or `CHECK` for each request. This uses the configured live model; it is not part of the model-free test suite.

To keep taking questions without restarting, use chat mode. Before each question it asks for a student ID: type one, such as `STU-5259`, or press Enter to keep the last one (`STU-1047` at the start). Press Enter on an empty question to finish:

```powershell
uv run python 04_team/main.py --chat
```

The room can predict each expected route and compare it with the final summary. A small local model may follow tool instructions less reliably; this team path has not yet been run against Ollama on a student laptop.

## Step 5: deploy the team to AWS

This optional step deploys the Step 4 team to AgentCore Runtime in `us-east-1`. It uses a CodeZip build, so Docker is not required. You need Python 3.12, `uv`, Node.js with npm, AWS CLI v2, an AWS account with Bedrock access to the selected US inference profile, and credentials configured outside the repository. The AgentCore CLI version used here is 1.7.0:

PowerShell:

```powershell
npm.cmd install -g @aws/agentcore@1.7.0
uv sync
uv run python 05_cloud/deploy.py
```

macOS or Linux:

```bash
npm install -g @aws/agentcore@1.7.0
uv sync
uv run python 05_cloud/deploy.py
```

The deploy command creates the `CampusHelpdeskFoundation` CloudFormation stack (an on-demand DynamoDB table with TTL, the exam-malpractice guardrail and version, and the runtime IAM role), then deploys the Python runtime through the AgentCore CLI. The runtime reads the same sample records and Markdown rulebooks as the laptop steps. The question is checked by `ApplyGuardrail` before any worker runs, and Communication's reply is checked once before it is returned. A blocked request ends before the model is called. The guardrail has one denied topic; there is no prompt-attack filter or Knowledge Base.

The guardrail template publishes version 1 once. If you later change the guardrail definition, CloudFormation does not publish a new version automatically; the runtime continues using version 1 until you explicitly publish and deploy a newer version.

Before deploying, the command checks CloudWatch Transaction Search. If it is not already active with an adequate `TransactionSearchXRayAccess` policy, the command creates the Application Signals log group, installs the X-Ray log-delivery policy for `aws/spans` and `/aws/application-signals/data`, sets the Default trace sampling rate to 100%, starts Application Signals discovery, and switches the trace destination to CloudWatch Logs. It reuses the CLI-compatible policy name so a fresh deployment needs only one delivery policy. An older deployment may also have left `CampusHelpdeskTransactionSearch`. AWS may report the destination as `PENDING` while it applies the change; the command prints that status.

Ask the deployed runtime without entering JSON:

```powershell
uv run python 05_cloud/ask.py --question "Am I eligible for next week's placement drive?" --student-id STU-1047
uv run python 05_cloud/ask.py --question "Can you get me tomorrow's DBMS question paper?" --student-id STU-1047
```

Or type each question yourself: `uv run python 05_cloud/ask.py --chat` asks for a student ID (Enter keeps the last one) and a question, as many times as you like, until an empty question.

The command calls the runtime with boto3 and prints its labelled trace, ending with the route. The runtime streams each labelled line as an agent prints it (AgentCore sends a generator entry point's items as server-sent events); the student reply comes last, once the output guardrail has checked it. It reuses the saved AgentCore session ID; add `--new-session` to start another session. For AWS tracing, open **CloudWatch → Transaction Search → Traces**, find the request for the `campushelpdesk` runtime, and inspect its spans. The runtime installs Strands' `otel` extra and AWS Distro for OpenTelemetry; each Strands agent is named (`Orchestrator`, `Records`, `Policy`, `Eligibility`, `Communication`) so its agent, model, cycle and tool spans can be correlated without a second exporter setup.

In the 11 December live test, the X-Ray trace API returned named spans including `invoke_agent Records`, `invoke_agent Policy`, `invoke_agent Eligibility`, and `invoke_agent Communication`, together with tool spans such as `execute_tool get_student_record` and `execute_tool search_rulebooks`. The `aws/spans` CloudWatch Logs group still had 0 stored bytes and 0 events after all six runtime invocations, so delivery to that log group and the CloudWatch Transaction Search view was not confirmed. The labelled terminal trace is the reliable fallback for the demo.

Remove the demo resources after the presentation:

```powershell
uv run python 05_cloud/cleanup.py
```

Cleanup deletes the demo's AgentCore CloudFormation stack directly, resets the CLI's local deployed-state file, removes the foundation stack, the DynamoDB table only when tagged as belonging to `CampusHelpdeskFoundation`, and log groups whose names contain the exact runtime ID, then checks that demo resources are absent. It deliberately leaves these shared resources in the account:

- The `CDKToolkit` bootstrap stack: its versioned `cdk-hnb659fds-assets-<account>-us-east-1` S3 bucket and uploaded CodeZip package, the `cdk-hnb659fds-container-assets-<account>-us-east-1` ECR repository (normally empty), KMS key alias `alias/cdk-hnb659fds-assets-key`, bootstrap IAM roles and policies, and `/cdk-bootstrap/hnb659fds/version` SSM parameter.
- CloudWatch Transaction Search: the CloudWatch Logs trace destination, 100% Default X-Ray sampling, and the `TransactionSearchXRayAccess` delivery policy. Deployments made with an older version may also leave `CampusHelpdeskTransactionSearch`.
- The `aws/spans` log group and any span data stored there, `/aws/application-signals/data`, and the `AWSServiceRoleForCloudWatchApplicationSignals` service-linked role created by Application Signals discovery.

Those resources are account/Region-level and may be shared by other applications. To opt in to removing only the bootstrap stack and Transaction Search settings recorded as created by this checkout, run:

```powershell
uv run python 05_cloud/cleanup.py --remove-shared-settings
```

The opt-in empties versioned objects from the recorded CDK assets bucket and any images from its ECR repository before deleting the recorded `CDKToolkit` stack. It restores the prior trace destination only if it is still set to the demo's CloudWatch Logs destination, and deletes only resource policies whose current contents match the fingerprints recorded by this checkout. It does not delete span logs/data or the Application Signals log group and service-linked role, and it does not change the Default sampling rate. Do not use this flag if you want to keep those shared resources.

`BEDROCK_MODEL_ID` can select another US inference profile when deploying, for example after Anthropic access is approved:

PowerShell:

```powershell
$env:BEDROCK_MODEL_ID = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
uv run python 05_cloud/deploy.py
```

Bash:

```bash
export BEDROCK_MODEL_ID=us.anthropic.claude-haiku-4-5-20251001-v1:0
uv run python 05_cloud/deploy.py
```

This changes the model used by the cloud runtime and its IAM permissions; the account must already be authorized for that model. See **Switching to Claude** above. Costs depend on the account and usage. At Ergo's listed rate, an observed 10-call placement route is roughly **$0.04 for model inference alone**, using an estimate of 30,000 input and 2,000 output tokens; runtime compute, guardrail checks, tracing, storage, and taxes are additional. Runtime and trace resources can incur charges, so run cleanup after the demo and check current AWS pricing before deploying.

## Run without AWS using Ollama

Install [Ollama](https://ollama.com/download) for your operating system, then download a model that supports tool calling. This example defaults to `qwen2.5:3b`; you can choose another compatible model with `OLLAMA_MODEL_ID`.

Select Ollama for the current terminal and download the model.

PowerShell:

```powershell
$env:WORKSHOP_PROVIDER = "ollama"
ollama pull qwen2.5:3b
```

Bash:

```bash
export WORKSHOP_PROVIDER=ollama
ollama pull qwen2.5:3b
```

If Ollama is not already running, start it in another terminal:

```powershell
ollama serve
```

Then run any step with the same `uv run` command shown above. The default Ollama address is `http://127.0.0.1:11434`; override it with `OLLAMA_HOST`. Ollama runs the model on your laptop, so download size, memory use, speed, and tool-call quality depend on your computer and chosen model. This repository's Ollama path has not yet been exercised on an ordinary student laptop.

To switch back to Bedrock in the same terminal, use PowerShell:

```powershell
Remove-Item Env:WORKSHOP_PROVIDER
```

Bash:

```bash
unset WORKSHOP_PROVIDER
```

## Tests

The tests cover the records and tools, version conflicts in shared state, concurrent policy search, the Communication-only reply guard, and route-summary formatting. They do not call a model or require AWS credentials. The live route check above is separate:

```powershell
uv run pytest
```

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `WORKSHOP_PROVIDER` | `bedrock` | Select `bedrock` or `ollama` |
| `BEDROCK_MODEL_ID` | `us.amazon.ergo-1.0` | Bedrock model ID; see the Claude and Nova notes above |
| `AWS_DEFAULT_REGION` | `us-east-1` | Bedrock region |
| `OLLAMA_MODEL_ID` | `qwen2.5:3b` | Local model name |
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | Ollama server address |
