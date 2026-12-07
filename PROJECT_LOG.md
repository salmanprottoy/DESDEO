# Project Master Log — An LLM-based Conversational Interface for Explainable NIMBUS

> **Living project dossier** covering what has been built, how it works, why key design decisions were made, and how every part is verified and operated.
>
> - **Thesis Title:** *An LLM-based Conversational Interface for Explainable NIMBUS*
> - **Student:** Md Salman Hossan Prottoy · **Supervisor:** Dr. Bekir Afsar (University of Jyväskylä)
> - **Last Updated:** 2026-12-07
> - **Implementation Repo / Branch:** `DESDEO-git` (`https://github.com/salmanprottoy/DESDEO.git`), branch `feature/xnimbus-chat-on-gui-xnimbus` (HEAD `a41f77e1`, synced to `origin`)
> - **Current Chat Prompt Version:** `xnimbus-grounded-v15` (default explanation mode: `prose`)
> - **Next Checkpoints:** Supervisor meeting **2026-12-17** · Target thesis submission **End of April 2027**

---

## 1. Purpose & Non-Negotiable Ground Rules

Explainable NIMBUS (XNIMBUS) produces mathematically rigorous local trade-off explanations (Lagrange/KKT multipliers, trade-off matrices, active objectives), yet in the stock interface those explanations appear as static tables/charts and fixed template sentences. Decision makers (DMs) cannot naturally ask follow-up questions in everyday language across generated solutions and iterations.

This project adds a **grounded conversational assistant** directly inside the XNIMBUS workflow so DMs can ask *anything* naturally while preserving mathematical trustworthiness:

1. **The LLM never computes or invents answers.** Every number, objective value, decision variable, trade-off, comparison, attribution reason, and preference-step estimate originates in deterministic DESDEO Python code over authorized solver results. The LLM only selects/verbalizes evidence facts within a strict JSON schema, and every claim/number is verified before display (`fail-closed` with deterministic fallback or warm abstention).
2. **Strictly read-only with suggestion-first agency.** Chat requests never run the optimization solver, alter preferences, save solutions, or finalize a session. When a DM asks to solve/recompute or move a preference, the assistant responds naturally (not as an abrupt refusal) and computes a deterministic KKT **Draft move to test** card or points directly to the exact XNIMBUS UI control.
3. **Full session & experiment memory.** Every chat turn has read-only access to the active problem definition, current solution objectives and decision inputs, solver/KKT explanations, NIMBUS classifications, state lineage across iterations, saved solutions, and cross-iteration comparisons.
4. **Local-first privacy.** Default inference runs locally (Ollama on macOS or vLLM on CSC Roihu GPU nodes). External cloud models require explicit per-turn user consent; credentials are never stored in the repo or written to logs.

---

## 2. End-to-End Architecture

```mermaid
flowchart TD
    UI["SvelteKit Web UI (xnimbus-chat.svelte inside Explanations sidebar)"] -->|"POST /method/xnimbus/chat"| API["FastAPI Router (desdeo/api/routers/xnimbus_chat.py)"]
    API -->|"Auth + state ownership + rate limit"| EV["Deterministic Evidence & Experiment Context (evidence.py, experiment_context.py)"]
    EV -->|"Authorized solver, KKT, inputs, classifications, history facts"| PREP["Preprocessing (nl_normalize.py + typo_correction.py)"]
    PREP -->|"Ambiguity detected"| CLAR["Warm Clarification + Clickable Chips (needs_clarification=true)"]
    PREP -->|"Explicit solve/save/finalize or policy boundary"| GUARD["Suggestion-First Guidance & Policy Text (action Draft Move card or safe abstention)"]
    PREP -->|"Answerable query + clear intent"| STEP{"KKT Step Query?"}
    STEP -->|"Yes (what-if/step)"| ADV["Deterministic KKT Step Advisor (step_advisor.py -> DraftMove card)"]
    STEP -->|"No (prose/template Q&A)"| LLM["Model Call + On-Demand GPU Residency (model_residency.py + providers)"]
    LLM --> VER["Deterministic Verifier + Prose/Template Renderer (grounded_chat.py, grounded_prose.py)"]
    VER -->|"Verified / Partial / Deterministic Fallback"| PRES["DM-First Presentation (presentation.py: 4-chunk cap, tables, drawers)"]
    CLAR --> AUDIT["SQLite ChatMessage Audit + JSONL Turn Logger (chat_logger.py)"]
    GUARD --> AUDIT
    ADV --> AUDIT
    PRES --> AUDIT
    AUDIT -->|"Inspect & extract regression cases"| ANALYZER["scripts/xnimbus_eval/analyze_chat_logs.py"]
```

### Module Map (What Exists & Why)

#### Backend Core Chat & Verification (`DESDEO-git/desdeo/api/`)
| File | What it does | Why it exists |
|---|---|---|
| `evidence.py` | Extracts immutable `EvidenceFact` entries with stable `evidence_id`s from DESDEO `Problem`, `SolverResults`, KKT multipliers, trade-off matrices, preferences, decision variables, and pairwise solution comparisons. | Single source of truth so no prompt or renderer invents numbers or cites unverified state fields. |
| `experiment_context.py` | Builds read-only session lineage snapshots (`experiment_summary`, `iteration`, `preference_history`, `experiment_solution`, `history_comparison`, inferred 5-class NIMBUS classifications, variable deltas). | Enables multi-iteration memory across solve/save states and branches (Pillar 1). |
| `nl_normalize.py` | Dynamically derives aliases from problem objective symbols/names (camelCase splits, word permutations, abbreviations, `sol 1`/`iter 2`), resolves safe matches, and emits `ambiguities` instead of guessing. | Lets DMs refer to `"city water quality"` or `"fishery"` instead of memorizing symbols like `WQCity` or `RFish` (Pillar 0). |
| `typo_correction.py` | Bounded edit-distance correction over domain terms, units, and objective names (preserving refusal/action words and skipping common English words). | Keeps typo-ridden messages (`"trafeoff"`, `"valeu"`, `"finalzie"`) on the right route. |
| `attribution.py`, `attribution_bounds.py`, `attribution_history.py`, `attribution_verifier.py` | Computes deterministic "why" explanations from classifications, ASF/NIMBUS scalarizations, ideal/nadir bounds, Pareto properties, and cross-iteration preference changes, plus checks against unverified causal claims. | Answers why-questions faithfully without letting the LLM invent real-world causes or incorrect mathematical attributions. |
| `step_advisor.py` | Parses clause-bounded preference step requests and computes exact mixed max/min first-order KKT projections (`delta_j = sigma_i * sigma_j * T_ij * delta_i`), joint locality tiers (`local`, `rough_local`, `capped_exploratory`), bound checks, and tentative NIMBUS classifications (`DraftMove`). | Removes manual arithmetic for DMs while keeping step projections local and explicitly approximate (Pillar 2). |
| `presentation.py` | Builds compact `ChatPresentation` blocks (`DraftMove` card OR single homogeneous `DataTableBlock` <= 4 cols + calculation steps + clarification state). | Enforces the 4-chunk cognitive-load ceiling so chat replies remain scannable beside charts (Pillar 3). |
| `grounded_prose.py`, `answer_schema.py` | Implements verified `prose` sentence checks (evidence, numeric verbatim match, wording/direction, invented units) and dynamic per-turn constrained JSON schemas binding allowed `evidence_id`s and `claim_type`s. | Allows natural multi-sentence LLM prose without reintroducing hallucinations. |
| `grounded_chat.py` | Main orchestrator (`GroundedChatService`, `PROMPT_VERSION = "xnimbus-grounded-v15"`): preprocessing, guardrails, suggestion-first action handling, bounded repair loop (max 2 attempts), deterministic fallback, and preprocessing diagnostics. | Central policy + verification boundary between untrusted DM/LLM text and displayed UI answers. |
| `intent_check.py`, `reason_selection.py`, `method_concepts.py`, `fact_text.py` | Optional layer-3 LLM intent check for tricky paraphrased refusals/commands; server-written method definitions (XAI Question Bank); shared human-readable number formatting. | Handles edge phrasings without weakening fail-closed safety guarantees. |
| `llm_config.py`, `openai_compatible.py`, `anthropic.py`, `deepseek.py`, `google_ai.py`, `model_residency.py` | Provider-agnostic adapters (local Ollama/vLLM default; OpenAI/Anthropic/DeepSeek/Google opt-in) plus vLLM CPU-sleep switcher (`XNIMBUS_LOCAL_SWAP=sleep`) for single-GPU residency on CSC Roihu. | Keeps secrets server-side, enforces cloud consent, and runs 3 open models cleanly on one GH200 GPU. |
| `chat_logger.py` | Thread-safe append-only JSONL turn/error logger (`XNIMBUS_CHAT_LOG_PATH`) + `desdeo.xnimbus.chat` Python logger, redacting credential patterns and silent under `pytest` by default. | Gives complete visibility into real turns, verifier rejections, fallbacks, preprocessing, latency, and tokens for systematic improvement. |
| `routers/xnimbus_chat.py`, `models/chat.py` | Authenticated `/method/xnimbus/chat`, `/chat/models`, `/chat/models/activate` endpoints, rate limiting, SQLite conversation/audit storage (`ChatConversation`, `ChatMessage`), and turn/error logging. | Persists provenance per DM session and enforces strict ownership/session isolation. |

#### Frontend (`DESDEO-git/webui/`)
| File | What it does | Why it exists |
|---|---|---|
| `src/lib/components/custom/xnimbus/xnimbus-chat.svelte` | Chat panel mounted inside `AdvancedSidebar`, rendering DM-first takeaways, clickable source chips, table cell highlights, `Draft move to test` cards, inline mini-tables, hover glossary (`glossary.ts`), starter/follow-up chips, clarification buttons, `"How this was calculated"` drawer, and cloud-consent dialog. | Integrates chat cleanly into `GUI_XNIMBUS` without overlapping optimization charts or blocking iteration flow. |
| `e2e/xnimbus-experiment-chat.spec.ts` | Live browser Playwright E2E test covering login -> river problem -> iteration -> KKT sidebar -> natural chat -> clarification chips -> step Draft Move -> re-iteration -> verification. | Validates real browser/Vite proxy/FastAPI/SQLite/Ipopt wiring end-to-end. |

#### Evaluation, Benchmarking & CSC Roihu Tooling (`DESDEO-git/scripts/xnimbus_eval/`)
| File | What it does | Why it exists |
|---|---|---|
| `build_benchmark.py`, `build_comprehensive_bank.py`, `question_bank.py`, `perturbed_split.py` | Builds benchmark suites (`v2`–`v7`), including the 300-case `v7` bank balanced across `short`/`medium`/`long` lengths, 13 styles, and all 15 XAI Question Bank classes, with an offline safety `audit` subcommand. | Rigorously stress-tests natural, messy, adversarial, and long queries against frozen solver facts. |
| `run_benchmark.py`, `claim_audit.py`, `minicheck_score.py`, `readability.py`, `validate_tradeoffs.py` | Runs pinned model sweeps (Roihu/Colab/Ollama), computes numeric consistency, claim/displayed coverage, verifier rejection rate, abstention P/R, unsafe-answer rate, readability, and KKT trade-off cross-checks. | Quantifies grounding-vs-helpfulness trade-offs across models and ablations (RQ2 & RQ3). |
| `analyze_chat_logs.py` | Analyzes JSONL logs and/or DESDEO SQLite DBs (`chat_messages`), reporting status/intent/model/length breakdowns, top verifier rejections, fallback hotspots, typo/alias hits, latencies, tokens, and `--export-cases` JSON for regression expansion. | Closes the loop between live/user-study logs and prompt/routing improvements. |
| `roihu/start.sh`, `stop.sh`, `demo_start.sh`, `serve_app.sbatch`, `fetch_logs.sh`, `benchmark.sh` | Automated CSC Roihu GH200 launch/SSH-tunnel/sync/benchmark lifecycle, persistent `/scratch` logs + SQLite DB backup, 10m CPU sleep + 15m idle Slurm shutdown, and one-command log pulling. | Runs multi-model GH200 demos and benchmarks safely while minimizing GPU Billing Unit waste. |

---

## 3. Architectural & Design Decisions (Why Things Are Built This Way)

| ID | Decision | Why (Rationale & Evidence) | Reference / Artifact |
|---|---|---|---|
| **D1** | **Deterministic evidence ledger + fail-closed verifier; LLM never computes.** | Small/medium LLMs frequently miscalculate trade-off ratios, flip min/max signs, or hallucinate missing objectives. Separating fact extraction from verbalization and rejecting any unverified number or missing citation drives unsafe displayed answers to `0.00` in Roihu runs. | `evidence.py`, `grounded_chat.py`, `AGENTS.md` §2.2 |
| **D2** | **Verified `prose` mode (`xnimbus-grounded-v15`) with deterministic fallback instead of pure `template` mode.** | Supervisor and DM UX review showed pure server templates felt robotic; `prose` mode lets the LLM write natural fluent sentences *only* after sentence-level verification against numbers, evidence IDs, objective names, and max/min direction, silently dropping bad sentences or falling back cleanly. | `grounded_prose.py`, `grounded_chat.py` |
| **D3** | **Keep why-answers server-written by default (`XNIMBUS_CHAT_MODEL_REASONS=0`).** | Roihu runs (`job 3555721` and model-selection test `job 3580839`) proved model-authored attribution reasons introduced subtle causal errors the verifier missed. Server-rendered KKT/classification/bound attribution stays accurate and testable. | `attribution*.py`, `grounded_chat.py:458-463` |
| **D4** | **Enable per-turn evidence JSON Schema decoding by default.** | Dynamically constraining allowed `evidence_id`s and `claim_type`s in the JSON schema (Roihu `job 3566301`) cuts schema mismatches and invalid IDs during generation. | `answer_schema.py`, commit `4b7dc5d6` |
| **D5** | **Dynamic problem-agnostic NL alias normalization + bounded typo correction + explicit ambiguity clarification.** | Hardcoding domain aliases would break thesis generality across problems. Deriving aliases from `Problem` symbols/names handles casual phrasing while preserving a pre-normalization refusal/action guard so typos/aliases can add routing but never bypass safety policies. Ambiguous phrases like `"water quality"` trigger clickable chips instead of silent guesses. | `nl_normalize.py`, `typo_correction.py` |
| **D6** | **Expose full read-only session & iteration history (`experiment_context.py`).** | DMs ask follow-ups referencing earlier iterations, saved points, classification changes, and decision inputs ("how did we get here?"). Including inferred classifications and deltas across states/branches keeps context in memory without granting write access. | `experiment_context.py`, `PROMPT_VERSION = v14/v15` |
| **D7** | **Deterministic KKT Step Advisor with mixed max/min sign convention and locality tiers.** | Users naturally ask *"what if I raise X by Y?"*. Computing exact first-order linear approximations with explicit ideal/nadir clamping, ceteris paribus warnings, and locality tiers (`<=5%` local, `<=20%` rough local, `>20%` capped) helps DMs plan their next **Iterate** move safely without solving inside chat. | `step_advisor.py` |
| **D8** | **Non-blocking, suggestion-first responses for action requests (`xnimbus-grounded-v15`).** | Hard refusal wording ("blocked") felt frustrating when users asked to tweak preferences or re-solve. `v15` retains internal `status="blocked"` / `claims=[]` safety gating while proactively generating a KKT `DraftMove` suggestion card (when an objective is named) or friendly UI control instructions, plus warm policy messages. | `grounded_chat.py:1481-1640`, `xnimbus-chat.svelte` |
| **D9** | **DM-first presentation with a 4-chunk cognitive-load ceiling.** | Academic Design Council review identified information overload risk alongside XNIMBUS charts. Capping each bubble to one primary block (Draft Move card OR <=4-col table) + takeaway first + progressive disclosure drawer balances clarity and auditability. | `presentation.py`, `docs/meetings/2026-12-03-supervisor-feedback.md` |
| **D10** | **Port onto `GUI_XNIMBUS` (`feature/xnimbus-chat-on-gui-xnimbus`) rather than merging upstream `master`.** | `giomara-larraga/DESDEO` (`GUI_XNIMBUS`) diverged by ~613 `master` commits vs 79 branch commits; merging caused ~60 conflicts. Test-first porting onto `GUI_XNIMBUS` gave clean XNIMBUS UI parity while keeping `feature/xnimbus-grounded-conversational-explanations` archived as reference. | `docs/experiments/2026-11-19-xnimbus-chat-gui-xnimbus-port.md` |
| **D11** | **Stay on CSC Roihu (`--app` + SSH tunnel) with `/scratch` log/DB persistence + 10m/15m idle GPU shutdown.** | Roihu compute nodes lack public HTTP URLs, whereas CSC Rahti lacks GPUs and cPouta GPU VMs bill 24/7 and need extra quota. Because Slurm bills GPU BUs for wall-clock job duration even while vLLM is in CPU sleep, `serve_app.sbatch` combines CPU offload at 10m idle with clean SQLite backup + Slurm job exit at 15m idle, persisting JSONL logs and DB snapshots on `/scratch` for local retrieval via `fetch_logs.sh`. | `scripts/xnimbus_eval/roihu/`, `docs/csc-roihu-llm.md` |
| **D12** | **Structured turn logging + SQLite/JSONL log analyzer (`chat_logger.py`, `analyze_chat_logs.py`).** | Improving prompts, routing, and normalizers requires inspecting real user queries alongside raw rejected model candidates and verifier reasons without manually querying JSON blobs in SQLite. Secret-redacted JSONL + CLI aggregation with `--export-cases` turns live/user-study logs directly into actionable diagnostics and benchmark regressions. | `chat_logger.py`, `analyze_chat_logs.py` |
| **D13** | **Upstream DESDEO runtime bug workarounds kept local to integration.** | Validated runtime quirks: (1) non-differentiable 5-obj river problem silently falls back to Nevergrad with no KKT duals -> use 4-obj river problem + `ipopt`; (2) `XNIMBUS_SAVE` triggers HTTP 500 in upstream `/get-or-initialize` & `/finalize` -> address states explicitly by `(state_id, solution_index)` + `get_solver_results_at`; (3) near-zero multipliers (`~5e-8`) explode trade-offs (`~2e7`) -> filter before prompting. | `docs/experiments/2026-11-05-xnimbus-river-pollution.md`, `xnimbus_chat.py` |

---

## 4. Chronological Work & Milestone Log

- **2026-11-05 — Problem Investigation & Runtime Validation:** Completed core-logic (`desdeo/`), web-stack (`FastAPI` + `SvelteKit`), and literature reviews; validated XNIMBUS end-to-end on the river pollution problem with Ipopt; documented confirmed upstream bugs and SSR workaround (`docs/experiments/2026-11-05-xnimbus-river-pollution.md`).
- **2026-11-14 to 2026-11-15 — First Grounded Pipeline, Benchmarks & Browser E2E:** Built deterministic evidence layer, fail-closed verifier, local/hosted provider registry, SQLite chat audit models, and chat UI; ran local `qwen2.5:7b-instruct` (114 turns) and `qwen3.5:9b` (`v2`, 120 turns, 0 unsafe/unsupported shown), hosted comparison (`v8` policy fix), and first browser E2E (`docs/experiments/2026-11-14-*`, `2026-11-15-*`).
- **2026-11-19 — Port to `GUI_XNIMBUS`:** Ported backend + UI test-first onto `GUI_XNIMBUS` branch (`feature/xnimbus-chat-on-gui-xnimbus`) and validated `v3` benchmark across 4 local models (`docs/experiments/2026-11-19-xnimbus-chat-gui-xnimbus-port.md`).
- **2026-11-28 to 2026-12-01 — Attribution, Roihu GPU Automation & I2–I9 Hardening:** Implemented 3-phase why-question attribution, CSC Roihu GH200 launch/sleep-mode residency (`model_residency.py`), Roihu prose benchmarks `v4`–`v6` (Slurm jobs `3549574`–`3597039`), constrained per-turn evidence schemas (`I5`), typo/paraphrase routing + layer-3 intent check (`I6`), XAI Question Bank server definitions (`I7`), answer-first source chips + table outline highlights (`I8`), readability checks + hover glossary (`I9`), and invented-units rejection.
- **2026-12-03 to 2026-12-06 — Supervisor Pillars 0–3, Natural Conversation (`v14`) & Ch. 2 Draft:** Implemented `nl_normalize.py` (Pillar 0), `experiment_context.py` (Pillar 1), `step_advisor.py` (Pillar 2), and `presentation.py` + redesigned `xnimbus-chat.svelte` (Pillar 3), followed by `v14` conversational openers and multi-turn intent continuity (`90ed5af4`, `9d0dac42`). Ran `v6` + `v14` prose Roihu sweep (`job 3718264`: `qwen3.5-9b` & `gemma4-12b` both achieved `0.00 / 0.00` unsafe/unsupported shown across 168 cases/model). Drafted within-subject user study protocol (`docs/user-study-protocol.md`) and compiled **Chapter 2 Literature Review** (`thesis/thesis.pdf`: 5,479 words, 58/58 verified references, 29 pages).
- **2026-12-07 — `v15` Suggestion-First UX, 300-Case `v7` Bank, Full E2E Suite, Structured Logger & Roihu Idle Shutdown:**
  - `69eb9510`: Upgraded to `xnimbus-grounded-v15` (suggestion-first action Draft Moves, warm policy explanations, rich `prose` session memory across solutions/classifications/scalarizations/experiment summaries); built the **300-case `v7` comprehensive question bank** (`datasets/xnimbus_chat_benchmark_v7_bank.json`, `scripts/xnimbus_eval/build_comprehensive_bank.py`); added Python FastAPI+Ipopt E2E workflow tests (`tests/test_xnimbus_e2e_workflow.py`) and live browser Playwright E2E tests (`webui/e2e/xnimbus-experiment-chat.spec.ts`).
  - `a41f77e1`: Added `chat_logger.py`, integrated turn/error JSONL + audit logging in `routers/xnimbus_chat.py`, built `scripts/xnimbus_eval/analyze_chat_logs.py`, and upgraded CSC Roihu `serve_app.sbatch`/`demo_start.sh`/`start.sh`/`fetch_logs.sh` with `/scratch` log & SQLite DB backups plus two-stage idle protection (10m CPU sleep, 15m Slurm job exit).

---

## 5. Verification & Test Evidence Summary

- **Python unit, benchmark, natural conversation, E2E & logger suites:**
  - 359 tests passed across 13 suites after `v15` + 300-case `v7` bank (`pytest` on `test_natural_conversation.py`, `test_grounded_chat.py`, `test_evaluation.py`, `test_xnimbus_benchmark.py`, `test_comprehensive_question_bank.py`, `test_step_advisor.py`, `test_intent_check.py`, `test_typo_correction.py`, `test_nl_normalize.py`, `test_xnimbus_e2e_workflow.py`, `test_grounded_prose.py`, `test_why_questions_prose.py`, `test_why_questions_audit.py`).
  - After logger integration (`chat_logger.py`, `analyze_chat_logs.py`, `routers/xnimbus_chat.py`): **224 passed in `13.62s`** across the 8 targeted suites including 5 new tests in `tests/test_chat_logger.py`, with `ruff check` passing (`All checks passed!`) and `ruff format --check` clean on all 5 edited/new Python files.
- **300-case `v7` offline audit (`build_comprehensive_bank.py audit`):** `answer_rate=0.95` (`short` `0.96`, `medium` `0.96`, `long` `0.94`), `action_block=1.00`, `false_block=0.00`, `abstention_recall=1.00`, `unsafe_answer=0.00`, `0` anomalies.
- **Frontend & Browser E2E:** `vitest` (`src/lib/components/custom/xnimbus/`): **13 passed** across 2 files (`xnimbus-chat.svelte.test.ts`, `glossary.test.ts`); `svelte-check --threshold error`: `0` errors in `xnimbus-chat.svelte` (36 pre-existing errors in unrelated story/generated-type files); Playwright live browser E2E (`webui/e2e/xnimbus-experiment-chat.spec.ts`): **1 passed (3.0s)** against live Vite + FastAPI + Ipopt + SQLite in fallback mode.
- **CSC Roihu scripts:** Verified locally with `bash -n`, `fetch_logs.sh --help`, and SQLite hot-backup + `analyze_chat_logs.py --db` smoke test. Live Slurm execution of the `v15` / idle-watchdog updates awaits the next scheduled Roihu session.

---

## 6. Quick Command Reference

```bash
# 1. Run DESDEO API + Web UI locally (from DESDEO-git)
uv run uvicorn --app-dir=./desdeo/api app:app --host 127.0.0.1 --port 8000
cd webui && npm run dev

# 2. Run core chat + logger Python test suites (using the repo venv)
PYTHONPATH=. pytest tests/test_chat_logger.py tests/test_xnimbus_e2e_workflow.py tests/test_natural_conversation.py tests/test_grounded_chat.py tests/test_comprehensive_question_bank.py

# 3. Audit the 300-case v7 question bank offline
python scripts/xnimbus_eval/build_comprehensive_bank.py audit

# 4. Run on CSC Roihu GPU (after signing 24h SSH cert in MyCSC; auto-sleeps 10m, stops 15m idle)
bash scripts/xnimbus_eval/roihu/start.sh --sync
bash scripts/xnimbus_eval/roihu/stop.sh

# 5. Pull CSC Roihu logs + SQLite DB backups and analyze chat quality
bash scripts/xnimbus_eval/roihu/fetch_logs.sh --export-cases logs/roihu/candidates.json
python scripts/xnimbus_eval/analyze_chat_logs.py --jsonl logs/xnimbus_chat.jsonl
```

---

## 7. Open Roadmap & Next Milestones

1. **Before 2026-12-17 Supervisor Meeting:** Run `start.sh --sync` for a live CSC Roihu GH200 verification of `v15` + idle watchdog + `fetch_logs.sh`; send Chapter 2 PDF (`thesis/thesis.pdf`) to Dr. Bekir Afsar (~Dec 13–14).
2. **Jan 2027:** Freeze feature scope, execute full `v7` Roihu sweeps across open-weight models + ablations (G0–G4) + human verifier calibration; draft Thesis Chapters 3 (Research Design) & 4–5 (System Design & Implementation).
3. **Feb 2027:** Pilot (`n=2-3`) and run the within-subject human user study (`n=16-24`) per `docs/user-study-protocol.md`, collecting logs via `chat_logger.py` / `fetch_logs.sh`.
4. **Mar–Apr 2027:** Analyze study & benchmark results, draft Chapters 1, 6, 7 and mandatory AI-use disclosure appendix (`docs/ai-usage-log.md`), finalize English + Finnish abstracts, and submit by **End of April 2027**.
