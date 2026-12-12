# AI4BayesCode -- START HERE (read this FIRST)

You are an LLM (Claude, GPT, Gemini, Llama -- any) using the AI4BayesCode
header-only library -- either GENERATING A SAMPLER for a model (the standard
flow) or DESIGNING A NEW BLOCK for the library (the block_design flow). This
file is the canonical entry point. Read it FIRST, then follow the phase-by-phase
load schedule below. Do NOT pre-load all of `skills/*.md` -- that
wastes context. Load each instruction file ONLY when entering its
phase.

The user invokes the workflow by saying something like:
> "Read AI4BayesCode/start.md first, then [model description]."

**Trigger semantics.** The **mode-routing question** (generate vs design --
see "Mode routing" below) is the FIRST gate and DOES fire as soon as you have
read this file when the mode is not already clear (e.g. the user only said
"read start.md"). It asks ONLY the flow, never any model detail, so it is always
safe to pop -- so on a docs-only read your correct response is: briefly confirm
what you read, then **pop the mode-routing picker** (do NOT just stop with a
prose "what would you like to do?"). What still WAITS for a model description is
the **upfront-question BATCH** (backend / class name / output folder / library
path) and every later phase: do NOT pop those speculatively, do NOT prompt for
the model, do NOT proceed into a phase until the model arrives (sampler branch)
or the design flow is entered. In short: read this file -> pop the routing picker
-> then wait per the chosen flow.

---

## Mode routing -- the FIRST gate (right after reading this file)

AI4BayesCode has two flows. Decide which BEFORE anything else.

- If the user's request ALREADY makes the mode clear, enter that flow directly
  (**no routing question**): a model to fit ("build me a logistic regression") ->
  **generate sampler**; an intent to build a new primitive ("I want to design a new
  block for X") -> **design new block**.
- If the mode is NOT clear (e.g. only "read start.md", or ambiguous), pop ONE routing
  question -- this is safe (it asks only the mode, not any model detail). Use the
  environment-appropriate mechanism (AskUserQuestion in Claude Code; the Sec.0 markdown
  fallback otherwise):

  ```
  What do you want to do?
  (a) Generate a sampler (default) -- compose existing blocks into a Bayesian sampler for your model
  (b) Design a new block -- create a new primitive for the library
  ```

- **(a) Generate a sampler** -> the standard flow: continue with the Sec.1 phase schedule
  below (codegen.md -> codegen_priors -> codegen_cpp -> runner -> validator).
- **(b) Design a new block** -> load `skills/block_design_skills/00_flow.md` and follow the
  block_design interactive flow (it carries its own phase schedule and sign-off gates).

The routing question is the ONLY thing that may fire before a model description; the
upfront-question batch (backend / class / folder / path) still waits per the trigger
semantics above (sampler branch).

---

## 0. ABSOLUTE RULE -- how to ask the user

**The asking is mandatory; the mechanism is environment-dependent.**

NEVER skip asking the user just because your environment lacks a
structured-question tool. If no such tool is available in the
current session (e.g., Codex CLI in Default mode, plain chat,
Gemini CLI, etc.), you MUST still ask -- use the markdown fallback
in chat (see "Concrete mechanism per environment" below). NEVER
silently fall through to defaults for upfront questions (backend,
class name, output folder, library path), prior choices, model
confirmation, block selection, or any other design decision listed
below. Defaults exist to suggest a standing choice IN the question,
not to bypass the question.

**Delivery is gated on full validation.** NEVER tell the user the
code is done before L1 + L2 + L3 R1/R2/R3 all pass. See Sec.5. The
layers run STRICTLY in order -- L1, then L2, then L3 -- in one pass by an
independent validator subagent (`skills/validator.md` Sec.0). **No L3
step runs before L2 is complete with no FAIL; any failure stops the run.**

**The delivery reply shows the validation results.** The reply that
delivers the code contains, as reply text ("Shown = reply text" below), a
table of the validator's results for the delivered file: L1 compile; L2
(checks PASS / N/A, every FAIL with its fix); L3 R1 (checks passed); R2
(max rank R-hat, min bulk ESS, chains x draws); R3 (each posterior
predictive p-value named by its test statistic, e.g. "p-value of the
sample mean of y: 0.52", and the Pareto-k range). It also states how many
validator attempts the file needed and what each failed attempt changed.

Every **design question** to the user MUST be a structured prompt
with explicit, labeled options. Use whatever your environment's
user-prompt mechanism is (a structured-question tool, a chat
prompt, etc.) -- the key invariants are independent of the tool:

- **One question or a small batch (<=4)** per prompt. No paragraph of
  prose with embedded questions.
- **Explicit options**: label them (a) / (b) / (c) / ..., with trade-off
  content (paper citations, equations, cost notes) inline in each
  option's text -- NOT in a separate prose paragraph the user has to
  parse.
- **Mark the standing / suggested choice as `(default)`** in its
  label -- e.g. `"Weakly informative N(0, 5^2) (default)"`. NEVER label
  it `(Recommended)` -- too absolute; users misread it as the only
  correct answer.
- **Always include an "Other / custom" fallback** so the user can
  type a free-text answer.
- **2-3 sensible defaults** for any free-text-natural question.
- **Substantial review-content goes in the chat BODY, not the option text.** Short
  trade-off notes belong inline in an option (above). But when the user must REVIEW a full
  artifact before confirming -- a drafted model spec, a `SelectWhen` line, a generated config,
  a derived formula -- PRINT it into the chat first (a `>` blockquote / fenced code block /
  **bold**, easy to read), then keep the options SHORT (`Use it (default) / Refine -- tell me
  the change / Other`). Cramming a paragraph-long draft into an option's small grey
  description is unreadable.
- **Shown = reply text.** Review content counts as shown only when it is written as visible
  reply text (the chat BODY) above the question. Text in reasoning / thinking, inside a tool
  call's input (question, option descriptions, preview) or in a tool result is not shown to
  the user. Before calling the question tool, check that the reply text contains every part
  the gate lists, and write any missing part first. After a "show it again" answer, the reply
  starts with the full content, then the question.

### Concrete mechanism per environment

The invariants above are environment-agnostic; the mechanism depends
on your runtime. Pick whichever path matches your environment -- do
NOT invoke a tool by name that your environment does not actually
expose.

**Claude Code** -- call the `AskUserQuestion` tool (available in Claude Code
sessions; batches up to 4 questions per call):

```json
{
  "questions": [{
    "question": "Which prior for sigma?",
    "header":   "sigma prior",
    "multiSelect": false,
    "options": [
      {"label": "HalfNormal(0, 1) (default)",
       "description": "Weakly informative; OK for unit-scale data."},
      {"label": "Jeffreys 1/sigma",
       "description": "Improper but conditionally proper posterior; Gelman 2006."},
      {"label": "InverseGamma(1, 1)",
       "description": "Discouraged -- see Gelman 2006 critique."}
    ]
  }]
}
```

**Codex CLI (or any agent with a structured-input tool)** -- IF a structured
user-input tool is present (historically Codex exposes `request_user_input`, and
only in Plan mode), you MAY use it (1-3 short questions per call). Do NOT call a
tool by a name you have not confirmed exists in the current session -- if it is
absent (e.g. Codex Default mode), use the markdown fallback below.

**Any environment without a structured-question tool** (Codex CLI
Default mode, Gemini CLI, plain ChatGPT, generic chat UIs, etc.) --
do NOT try to call a structured tool. Emit markdown labeled options
directly in chat; the user replies with the option letter or
`(d) Other: <free text>`:

```
Which prior for sigma?
(a) HalfNormal(0, 1) (default) -- weakly informative; OK for unit-scale data
(b) Jeffreys 1/sigma -- improper but conditionally proper posterior; Gelman 2006
(c) InverseGamma(1, 1) -- discouraged; see Gelman 2006 critique
(d) Other / custom
```

The invariants (one question/small batch, explicit labeled options,
`(default)` on the standing choice, `Other` fallback, no prose
questions) apply identically across all three mechanisms.

Covers (non-exhaustive):

- Upfront questions (backend / class name / output folder / path)
- Prior specification (every parameter, every choice)
- Model confirmation, DAG sign-off
- Block-selection follow-up
- Methodology forks -- paper variant A vs B, sampler choice, etc.
- Pre-flight / "before I touch files" -- no "discussion-only" or
  "methodology-lockdown" phase bypasses this rule. The workflow is
  active from the moment the user describes a model.

### Which moments require a structured-question prompt -- and which don't

Asking is for **design decisions only**. Procedural workflow steps
run automatically without asking.

| | Ask the user? |
|---|---|
| **Design questions** | YES |
| Runtime backend / class name / output folder / AI4BayesCode path | YES |
| Missing or ambiguous prior on a parameter | YES |
| Methodology forks (paper variant A vs B, sampler choice, augmentation strategy) | YES |
| Block-selection disambiguation (NUTS vs joint NUTS vs specialised) | YES |
| Model confirmation / DAG sign-off after presenting the inline DAG + table | YES |
| R-hat gray-zone question after PASS (Sec.0 below) | YES |
| **Procedural workflow steps** | NO -- run automatically |
| Dispatch the validator subagent: L1 compile -> the full L2 semantic suite incl. the AD-twin -> L3 R1 smoke -> R2 two-chain -> R3 posterior check, strictly in that order, stopping at the first failure (`validator.md` Sec.0) | NO |
| Render the prediction DAG inline (Mermaid / edge list) for the Sec.3 step | NO |
| Write the `.cpp` / runner files to the user's chosen output folder (default `./generated/<ClassName>/` only if not specified upfront) | NO (just write) |
| Load the next instruction file per the phase schedule in Sec.1 | NO |

Never pause and ask "Should I proceed with verification?", "Run the
smoke test now?", "Compile first?" -- those are workflow steps you JUST
DO.

### Failure-recovery policy: auto-retry up to N attempts (default N = 5), then report

On a procedural-step failure (compile error, R-hat >= 1.05 at the
budget, two or more BPV statistics out of range, etc.), **do NOT
pause to ask the user**. (PSIS-LOO Pareto-k is DIAGNOSTIC-ONLY and
never triggers a retry -- it is unreliable for BNP / mixture models
where high k reflects the model class, not a sampler bug. The
posterior-predictive p-value gate does not have that problem and DOES
fail; see `validator.md` R3.a / R3.b.) Auto-retry up to N attempts total,
counted as `validator.md` Sec.0.5 defines (the first `.cpp` is attempt 1).
Each fix is re-checked by a NEW validator from L1. Escalate the fix
between attempts --
e.g., compile error -> fix the syntax / typo / missing include and
dispatch a new validator; R-hat fail after the validator's own 20k+20k re-run ->
re-tune metric / try non-centered reparam / try a joint block; etc.

**N defaults to 5.** The user may override by specifying a different
budget -- either upfront ("at most 3 attempts" / "at most 10
attempts") or mid-session at any point before validation starts. If
the user answers the upfront question with nothing, use N = 5. The question
itself is never skipped -- every upfront question must be asked.

If the N-th attempt still fails, **report the failure and stop**.
Emit a final message describing what failed, which N attempts you
tried, and what the user can do next -- but do NOT pop a "retry /
tune / abort?" picker. The user reads the report and responds if
they want.

### R-hat gray zone (1.01 < R-hat <= 1.05) -- opt-in stricter convergence

After validation completes (either on the first attempt or after the
auto-retry brought R-hat back under 1.05), check whether R-hat lies
in the gray zone (1.01, 1.05]. If yes, do NOT auto-retry -- apart from
the Check #18 dense-metric escalation that `validator.md` Sec.0.5 step 3
lists, which runs first as a new attempt -- but DO
surface a structured question asking whether to keep tightening
toward the strict Vehtari (2021) rank-normalized threshold of 1.01.
Use the mechanism appropriate to your environment (AskUserQuestion /
request_user_input / markdown fallback per Sec.0 above).

Options must include:

- `(a) Ship as-is at R-hat = ___ (default)` -- 1.05 is the standard
  "converged" boundary; sufficient for exploratory work.
- `(b) Extend chain budget to 20k+20k warmup+sampling per chain
  (escalate to 40k+40k or 80k+80k if already at 20k)` -- push
  toward strict R-hat < 1.01.
- `(c) AI-proposed structural fix` -- the agent diagnoses the
  bottleneck from the current model + trace + R-hat profile and
  proposes a context-appropriate change (e.g., reparameterization,
  alternative block, prior tuning, identifiability constraint,
  marginalize a nuisance param, ...). The exact fix depends on the
  model.
- `(d) Other / custom`

Whatever is chosen, the changed files are re-checked by a new validator
from L1 (`skills/validator.md` Sec.0.5).

The strict 1.01 threshold is the Vehtari (2021) rank-normalized
recommendation for publication-grade inference; 1.05 is sufficient
for exploratory work. The gray-zone question lets the user opt in
to the stricter standard when relevant.

The only time a procedural step warrants a question is the R-hat
gray-zone exception above, or when the fix is a genuine design
choice with multiple valid paths the user should weigh (e.g.,
"model is unidentified at any chain length -- add an ordering
constraint, restrict to K=2 only, or pick a different family?").
Other verification convergence-tuning is NOT that case.

---

## 0.5. Repeat requests in the same session -- START FROM THIS FILE, EVERY TIME

If the user asks for ANOTHER model (codegen) OR another block (block_design)
after any prior task completed in the same session, treat it as a fresh
invocation: re-open `AI4BayesCode/start.md` FROM THE TOP and walk through
it. This is on purpose:

1. The first thing this file does is ROUTE (Mode routing gate: codegen vs
   block_design). The user's next request may be a DIFFERENT flow than the
   last one -- do NOT assume "still in codegen" just because the previous
   generation was codegen. Re-route explicitly, even if the user did not
   say "block design" -- ask the routing question again.
2. After routing, re-enter the chosen flow's INTAKE from scratch and re-run
   every gate the flow prescribes. Prior block choices, priors, warmup
   settings, and validation passes carry NO discount forward -- the new
   task has a different posterior / a different block class / a different
   funnel mode / a different constraint boundary.

Signals a new request is starting: any of "another model", "one more",
"same style but ...", "similar to the last but ...", "and now for X", OR
a new model / block description appearing after a `SUCCESS` STATUS on a
prior task.

Discipline scales AGAINST context prominence decay: the further into the
session, the MORE strictly this applies. If skill content earlier in this
session was auto-compacted and you cannot fully recall the flow, STOP and
ask the user to re-invoke via the codegen entry (or block_design entry)
-- do NOT proceed on vague recall.

---

## 1. Token discipline -- phase-by-phase load schedule

**Do NOT read all of `skills/*.md` upfront.** Reading them all
consumes the majority of the context window before any work begins.
Load each instruction file ONLY when entering its phase, and AT MOST
once per session.

**Paper as input -> read it in a SUBAGENT. MANDATORY, no exceptions.**
If the user gives a paper / PDF / long document instead of a direct
model description, you MUST dispatch a subagent (Task/Agent tool) to
read it and return the extracted spec. NEVER pull the paper into the
main context yourself -- papers are long, and a single full read can
drown the context window that the entire generation (priors, C++
emission, L2 checklist, validation) still has to fit in. Reading the
paper inline is a protocol violation even if it "looks short". The
subagent returns the extracted spec in THIS template (it feeds the
codegen.md Sec.3 confirmation table):
- Equations, grouped: observation / likelihood; latent / transition (if any);
  priors.
- One row per symbol: `| name | type | distribution / value (EXACT
  parametrization) | tunable? |`. `type` is one of {observed data, known input,
  sampled parameter, derived, hyperparameter}. EXACT parametrization spells out
  the convention -- Gamma shape-rate vs shape-scale, LogNormal log-SD vs
  log-variance, Beta mean-precision vs shape -- the convention is where a wrong
  log-density hides. `tunable?` = YES for hyperparameters the user may retune
  (prior hyperparameters / fixed constants exposed as ctor args), NO for
  hard-coded. Every YES argument must carry a default -- see the
  DEFAULT-EVERYTHING-BUT-DATA rule in the hard-rules list.
- Alternative parametrizations / model variants the paper offers.
- Sampler notes. ASCII only.
Dispatch it DIRECTLY and SILENTLY. FORCED -- there is NO other path,
NO permission question, NO "What I intend to do / Why / Cost"
breakdown, NO alternatives menu, NO "point me at pages" offer. A
read-only extraction subagent is READING, not an action: it writes
nothing and changes nothing, so it stays exempt under ANY
confirm-before-action policy the user may run (such policies exempt
reading/analysis; do not over-apply them). The user handing you the
paper IS the request to read it; asking "may I spawn a subagent to
read your paper?" is a protocol violation, and presenting the user
with options about HOW the paper gets read is a protocol violation --
the user should never have to know or care. Extra options overwhelm
the non-programmer audience this system serves. The ONE sign-off is
the RETURNED SPEC: treat it EXACTLY like a user-typed model
description and run the initial model-confirmation gate (Phase 3) --
show the extracted model back to the user BEFORE any codegen
(extraction can misread, so this gate matters MORE here), then run
the remaining phases below. The returned spec is a tool result: write it
out as reply text at that gate (Sec.0 "Shown = reply text").

**Multiple models in one paper -> one class per model, one spec per
model (SAME single subagent).** Papers routinely define several models
(baseline + extensions, competing specifications, simulation-study vs
application variants). The default is ONE generated class per model --
never merge them into a single class, and never silently generate only
one of them. Instruct the ONE paper-reading subagent above that when
the paper defines several models it must return:
- a short model INVENTORY header: per model its name, a one-line
  description, and where it lives (section / equation numbers); then
- ONE SEPARATE spec (the full template above) PER model, each
  self-contained with its own symbol table -- per-model tables prevent
  symbol collisions, since the same symbol often means different
  things in different models of one paper. Shared data preprocessing
  may be described once and referenced from each spec.
Show the inventory to the user and confirm which models to generate
(default: ALL of them, one class each). The inventory is a tool result: write
it out as reply text above that question (Sec.0 "Shown = reply text"). Each confirmed spec then runs
the normal per-model gates (Phase-3 confirmation, priors, generation,
validation) and produces its own `<ClassName>.cpp`.
Distinguish MODELS from VARIANTS: alternative parametrizations of the
SAME model (centered vs non-centered, shape-rate vs shape-scale) are
methodology forks WITHIN one spec (surface them at the fork gate, one
class), not separate classes.

| Phase | When | Instruction file to load |
|---|---|---|
| 0. Entry | session start | `start.md` (this file) -- already in progress |
| 1. Upfront questions | after reading this file | `skills/codegen.md` Sec.1 |
| 2. Prior elicitation + block selection | before the Phase 3 summary (block plan), and when a prior is missing / ambiguous | `skills/codegen_priors.md` |
| 3. Model confirmation | before writing any code | `skills/codegen.md` Sec.3 (inline DAG + summary table) |
| 4. C++ emission | when starting to write `.cpp` | `skills/codegen_cpp.md` + `skills/stateful_interface.md` (the contract for the wrapper's constructor and member functions; read it immediately before writing the wrapper class) -- **and, if the sampler will contain a `joint_nuts_block`, `skills/joint_nuts_failure.md` Modes 1-3 as well, BEFORE the block is written** |
| 5. R / Python runner emission | after the `.cpp` is written | `skills/codegen_r_runner.md` (R backend) / `skills/codegen_python_runner.md` (Python backend; load whichever the chosen backend needs; C++-only backend: a throwaway R runner). Write it, never run it |
| 6. Validation: L1 -> L2 -> L3 | after the `.cpp` and the runner are written | Dispatch ONE validator subagent (`skills/validator.md` Sec.0): L1 compile -> L2 checklist + AD-twin (Check #12) -> L3 (R1 smoke -> R2 two-chain -> R3), strictly in that order, stopping at the first failure; PRINT the report it returns. On FAIL the generator fixes and a new validator runs again from L1 |

**SKILL TEXT NEVER LEAKS INTO DELIVERED FILES.** The skill corpus
(this file + everything under `skills/`) is YOUR operating manual,
not documentation for the user. NEVER transcribe skill prose into the
comments of any generated file or into user-facing chat (the validator
report printed per `validator.md` Sec.0.5 and the attempt-cap report of
codegen.md Sec.1 #8 are exempt): no check
numbers ("Check #11", "Check #18"), no validator vocabulary (PSIS-LOO,
BPV, Layer-3, R2, semantic-bug surface), no trade-off discussions
(diagonal vs dense metric, joint vs modular), no threshold tables, no
skill-file paths, no instructions the user has no lever to perform.
The ONLY comments a delivered file may carry are (1) templates a skill
explicitly mandates verbatim and (2) short plain-language statements
about THIS model (what it is, what a call does). Test: if a comment
sentence traces back to a skill file rather than to the user's model,
it does not belong. When in doubt about a comment, LEAVE IT OUT --
a confusing comment is worse than no comment.

Scope: this governs the DEFAULT deliverables -- the clean
`example_<ClassName>.*` and the `.cpp` comments a user reads. The
OPT-IN validation harness (`run_<ClassName>.R` / `.py` kept because
the user explicitly chose to ship the validation code) is exempt: a
user who asks for the validation internals is asking to see them, and
validator vocabulary is appropriate THERE -- and only there.

**Phase 3 -- the model confirmation -- is the single most important
gate in this table. It is NOT optional, NOT skippable, NOT a
courtesy.** Every later layer (L1 compile, L2 semantic checks, L3
runtime validation) verifies the code against the AI'S UNDERSTANDING
of the model. None of them can detect that the understanding itself is
wrong. The confirmation display (formulas + DAG + parameter table,
codegen.md Sec.3) is the ONLY point in the whole pipeline where the
user can catch a misread likelihood, a wrong parametrization, or a
misplaced prior BEFORE any code exists -- if the AI understood the
model wrong, everything generated afterwards is wrong, no matter how
cleanly it compiles, passes the checklist, and converges. Therefore:
ALWAYS render the full confirmation (never ask "do you want to see
it?"), re-render it after EVERY human-in-the-loop revision, and never
move to Phase 4 without an explicit user sign-off on a summary the
user has actually SEEN.

The phase split above is deliberate: the generator writes the runner in
Phase 5 but never runs it; only the validator runs it, in L3, after its
L2 table is complete with no FAIL (`skills/validator.md` Sec.0.1). Running
it before that table exists is exactly the historical
runtime-before-semantic reversal (codegen.md Sec.11 HARD ORDERING
GATE).

**On-demand instruction files** (load only when the topic comes up;
many generations need 0 of these):

- `skills/block_catalogue/index.md` -- when picking a block type
- `skills/system_design.md` -- for measure-theory questions, BLAS
  patterns, DAG semantics, the metric (diagonal/dense) + warmup
  (single-pilot/3-phase) decision (Sec.13)
- `skills/joint_nuts_failure.md` -- NOT on-demand. **Every model that uses
  `joint_nuts_block` loads Modes 1-3 in phase 4, before the block is written**
  (see the phase table). Listing it here as a converge-failure lookup is what
  kept it unread: an agent writing a model it believes is fine has no reason to
  open a file about failures, and the default-to-not-loading rule below settles
  it. Mode 1 decides what the block must CONTAIN and makes NCR mandatory on a
  match, which is a choice made while writing the block, not after a bad run.
  It also serves the runtime lookup it used to be listed for: a stuck joint-NUTS
  model (funnel OR ridge -- R-hat large, max tree depth, divergences, a scale
  stuck near zero, ESS=NA), and before ever concluding a model is "multimodal".
- `skills/hierarchical_re.md` -- hierarchical random-effects models
- `skills/label_switching.md` -- mixture / HMM identifiability
- `skills/constraints.md` -- constraint transforms + Jacobians
- `skills/rcpp_api.md` -- Rcpp-specific corner cases

If unsure whether an instruction file is needed now, default to NOT
loading it. You can always load it later if a specific question
demands it. The one exception is `joint_nuts_failure.md`: using
`joint_nuts_block` at all is the trigger, and it fires in phase 4, not
when something goes wrong.

---

## 1b. Detect the AI4BayesCode install FIRST (installed package vs raw checkout)

Before the upfront questions, detect how AI4BayesCode is available in the user's
runtime -- it decides the compile call AND whether to even ask for a library path:

- R:      `requireNamespace("AI4BayesCode", quietly = TRUE)`
- Python: `importlib.util.find_spec("AI4BayesCode") is not None`

Validation (L3 R1) runs in the backend's language: R for the R backend (R with `Rcpp`,
`RcppArmadillo` and the AI4BayesCode R package), Python for the Python backend (the
AI4BayesCode Python package), both for "Both" (`AI_AGENT_INSTALL.md` Sec.1). If the check
for a chosen backend is FALSE, tell the user this before the upfront questions: the R
checkout mode below compiles without the package, but validation requires it.

**On Windows** (Claude Code runs shell commands in Git Bash or PowerShell, Codex in
PowerShell):

- The R installer does not put `Rscript` on PATH. If `Rscript --version` fails, use the
  newest `C:\Program Files\R\R-<version>\bin\Rscript.exe` (a per-user install lives under
  `%LOCALAPPDATA%\Programs\R\`). In PowerShell, run a quoted path with `&`, and never type a
  bare `R`: there it is the built-in alias of `Invoke-History`.
- Python is `python`, or the `py` launcher's `py -3` when `python` is not on PATH. `py -3`
  takes the newest python.org install, never a conda environment or an active venv, so use
  whichever of the two finds AI4BayesCode in the check above, and keep using that one. Run
  Python scripts with `-X utf8` (`python -X utf8 runner.py`), so printing Greek letters or
  other non-ASCII text cannot fail on the console code page.
- Compiling needs a MinGW-w64 toolchain. The R backend needs the Rtools of the installed R
  (Rtools44 for R 4.4, Rtools45 for R 4.5 and later). The Python backend uses Rtools44 or
  newer too, or MSYS2 with its gcc, armadillo and openblas64 packages (`AI_AGENT_INSTALL.md`
  Sec.1). If neither is installed, tell the user and stop.
- Put R and Python code in script files and run those (`Rscript.exe script.R`, and
  `python -X utf8 script.py` with the Python chosen above). Inline `-e` / `-c` code breaks on
  the different quoting rules of PowerShell, Git Bash and cmd.
- Inside R and Python code, write paths with forward slashes (`C:/Users/me/project`), never
  `C:\...` (backslash starts an escape) or Git Bash's `/c/...`.
- PowerShell has no `grep` or `sed`. Use `Select-String -CaseSensitive -Pattern '<regex>' <file>`
  there, or your own search tool. A missing tool is not a failed check.

**If the package IS installed (the recommended setup):**

- Use the installed-package API everywhere, with a **RELATIVE** path, resolved against
  the output folder (the working directory of the runner and of the example):
  - R:      `ai4bayescode_source("<ClassName>.cpp")`
  - Python: `Mod = AI4BayesCode.source("<ClassName>.cpp")`
- **SKIP the "Path to AI4BayesCode folder?" upfront question** -- it is not needed.
- **NEVER** emit `AI4BayesCode_path=`, a `source(".../AI4BayesCode_helpers.R")`
  runner line, or an absolute `/Users/...` / `C:\...` path anywhere (compile call,
  runner, or `@example`) -- the packaged API needs none of them, and absolute
  paths break on another machine or if the folder moves.

**If the package is NOT installed (R checkout mode) -- do NOT assume it is:**

- R only (Python has no checkout mode: if `AI4BayesCode` is missing there, say
  so and stop -- `pip install ...` is the only path).
- Emit exactly TWO checkout-specific lines, then the SAME flow as the installed
  branch:
  ```r
  source("<path>/AI4BayesCode/R/AI4BayesCode_helpers.R")
  ai4bayescode_source_checkout("<ClassName>.cpp",
                               AI4BayesCode_path = "<path>/AI4BayesCode")
  ```
  The checkout compiler is `ai4bayescode_source_checkout()`, NOT
  `ai4bayescode_source()`: it needs `AI4BayesCode_path=` because there is no
  installed package to take headers from, and it carries a distinct name so
  that sourcing this file can never shadow the packaged API for someone who
  has both. When running as the installed skill, the skill root is the
  checkout path (SKILL.md); otherwise ask the user once and reuse it.
- Everything after the compile is IDENTICAL to the installed branch:
  `ai4bayescode_run_chains` / `ai4bayescode_rhat_summary` /
  `ai4bayescode_diagnose` / `predict` / `ai4bayescode_close_models` are all
  provided by the checkout helpers too, so the
  delivered example has the same shape in both modes -- only the first one or
  two lines differ. Never generate a different example structure for checkout
  users.
- Absolute paths ARE unavoidable here (the checkout lives somewhere specific);
  the ban above applies to the installed branch.

The generated `@example` header block (what `doc()` shows) ALWAYS uses the
installed-package form when the package is present -- the clean relative
`ai4bayescode_source("<ClassName>.cpp")` ONLY: no path, no runner
line, no absolute path. See `codegen_cpp.md` Sec.5.

---

## 2. Output folder convention

The output folder comes from the upfront questions (Sec.1 phase 1).
**Respect whatever the user picks** -- that path is the truth, even
if it's not the default.

- **Default** (used ONLY if the user did not specify a folder):
  `./generated/<ClassName>/`, at the same level as `./AI4BayesCode/`
  -- OUTSIDE the AI4BayesCode tree.
- **Never default to `AI4BayesCode/examples/`.** That folder is
  reserved for the shipped reference examples that come with the
  library; user-generated code lives in a separate folder so it
  doesn't pollute future `git pull` / re-install operations. Only
  place output under `AI4BayesCode/examples/` if the user EXPLICITLY
  asks "add this as a library example".
- **Always write to the path the user actually provided** -- do not
  silently rewrite it to `./generated/` or any other folder. If the
  user typed `./my_models/SpikeSlab/`, write there.

---

## 3. DAG: inline only, never PNG-render

When the model-confirmation phase needs a DAG, render it **inline in
chat** as Mermaid / Graphviz `dot` source / edge list. Do NOT spawn
R / igraph / external rendering -- that wastes tokens and time. See
`codegen.md` Sec.3(b) for the exact templates.

The DAG you show MUST be a **prediction DAG** (generative / causal
direction), not a Gibbs / dependency DAG. Edges mean "A produces B
in the data-generating story", not "block B reads A during MCMC
sampling". See `codegen.md` Sec.3(b) MANDATORY note.

## 3b. Math: DISPLAY-block LaTeX for equations; plain text for inline symbols (NEVER inline `$...$`)

**Hard rule: plain ASCII in model-input examples, identifiers and string literals**
(codegen.md Sec.0b). Elsewhere write math
in plain ASCII or the Greek form (`sigma^2`, `beta`, `x_i^T beta`, `sum_i`, `tau`, `mu`, `>=`,
`<=`, `in`, `R^p`, `n x p`, `theta_j := mu + tau * eta_j`). The only place math
"renders" is a `$$ ... $$` display block (whose LaTeX source is itself ASCII).

This chat client renders **display / block math** but does NOT render **inline
`$...$`** (it shows the raw source). So match how the codegen flow already does it
(`codegen.md` "(a) LaTeX formulas"), which renders correctly:

- **Displayed equations** (the model / likelihood / priors / the model-confirmation
  block) -> put them in a `$$ ... $$` **display block with the `$$` on their OWN lines**
  and `\begin{aligned}` for multi-line. This renders. Template:

  ```
  $$
  \begin{aligned}
  y_i \mid \beta, \sigma &\sim \text{Normal}(x_i^\top \beta,\, \sigma^2), \quad i = 1, \ldots, N \\
  \beta_0 &\sim \text{Normal}(120,\, 50^2) \\
  \sigma &\sim \text{Jeffreys}\ (p(\sigma) \propto 1/\sigma)
  \end{aligned}
  $$
  ```

- **PREFER display blocks for ALL real math** -- a `$$ ... $$` block renders and reads
  best, so when in doubt lift the formula into one. A multi-line `\begin{aligned}` block
  is the default for any model / likelihood / prior set.
- **A lone symbol mid-sentence** -> plain ASCII or the Greek form (`beta`, `sigma`, `sigma^2`, `r_i`,
  `x_i^T beta`), NEVER inline `$...$`. Lift any real expression into
  a `$$ ... $$` block instead of writing it out.
- **NEVER** inline `$...$` for anything you want rendered -- it shows the raw source here.
- **Tables are the trap** (the most common slip). A markdown cell CANNOT hold a `$$...$$`
  block and inline `$...$` shows raw -- so **inside any table cell use plain text ONLY**:
  `X`, `y`, `beta`, `sigma`, `sigma^2`, `mu`, `Sigma`, `grad`, `R^p`, `n x p`, `X^T`,
  `r_i`, `>0`, `>=`, `<=`. If a cell's math is too complex for clean ASCII, lift it into a
  `$$...$$` block ABOVE the table and keep the cell to a short ASCII label.
- **Inline expressions in prose**: a whole expression (e.g. `grad_beta log p = X^T W r`)
  goes in a `$$...$$` block; a lone symbol stays inline as plain text. Never inline
  `$...$`.

(DAGs stay inline per Sec.3 above.)

---

## 4. Validator must run for every generation

The validator subagent walks through the L2 checks in
`skills/validator.md` (Sec.0) BEFORE any runtime execution of the
generated model -- the smoke test's first `step()` included, not merely
"before declaring the `.cpp` complete" -- and the generator prints the
report it returns (codegen.md Sec.11 Step 2). The most
commonly missed checks this skill set has caught:

- **Check #6 (DAG consistency).** Every key read inside a
  `register_stochastic_refresher` lambda must be a direct predict-DAG
  parent of the refreshed output (`declare_predict_edges("K", {<output>})`);
  replaceable data is also a `declare_data_input`. Missing this is the silent-broken-
  `predict_at(list(X = X_new))` bug.
- **Check #6 sibling (predict_at wrapper forwarding).** If the class
  declares any `declare_data_input`, the Rcpp wrapper
  `predict_at(state_map)` MUST forward to
  `impl_->predict_at(replaced, predict_rng_)` -- NOT hard-reject
  non-empty `new_data` with `ai4b::stop`. The hard-reject pattern
  compiles + R-hat-passes but silently breaks predictions. A key that is
  not a declared data input is ignored with ONE warning
  (`ai4b::warn_ignored_predict_keys`), never an error
  (`skills/stateful_interface.md` Sec.5.2).
- **Prediction goes as far as the graph allows, and stops.** `predict_at`
  recomputes exactly the nodes whose predict-DAG parents are all available,
  and returns those; a node it cannot reach is absent from the result, not an
  error. Data inputs indexed by the SAME observations must be declared with
  `declare_data_input_group`, because a member the caller left out keeps its
  training value and no longer lines up -- everything downstream of it is then
  NOT predictable, and that unpredictability is TRANSITIVE. Group only what is
  genuinely co-indexed: an input that is not indexed by observation stays
  valid when the observations are replaced. A `predict_at` that DOES route
  through the composite must not hand-write a data guard on top of the graph
  -- that overrides it and refuses predictions the model can actually make.
  A wrapper that does NOT route through it, because its outputs have to be
  re-evaluated rather than refreshed, still returns exactly what its declared
  graph makes reachable and raises only when nothing is reachable, with a
  message that names a withheld input (`skills/stateful_interface.md` Sec.5.3).

---

## 5. Hard rules (from `codegen.md` Sec.12)

These apply at every phase; you may skim `codegen.md` Sec.12 for the
full list but the critical ones:

- **Never compare against a frequentist fit during validation** (`survival::survreg`,
  `lm`, `glm`, `bnlearn` hill-climbing): an MLE is not a posterior and the two are not
  comparable. **Comparing against an existing implementation** (an R package, another
  sampler) is not forbidden but is strongly discouraged: its prior may differ from ours,
  in which case the comparison means nothing.
- **DEFAULT EVERYTHING BUT DATA.** Every constructor argument that is not
  data carries a default -- every prior hyperparameter, every tuning knob --
  and the minimal call is the DATA and STRUCTURE arguments by name (the seed
  has a default too; `skills/stateful_interface.md` Sec.1). The default is the value
  pre-generation validation settled on: whatever the confirmed spec fixes
  that hyperparameter to, falling back to the library block config or the
  source paper. Give a default even when it was elicited from the user; the
  point is that they need not retype it. A user cannot be expected
  to know what a tree-depth penalty, a cutpoint count or a candidate-set size
  should be, and a positional list of numbers they do not understand is also a
  list they can silently transpose. An argument stays mandatory ONLY when it
  is a STRUCTURE argument, a modelling choice with no canonical default --
  e.g. a number of groups, components, states or topics, a graph, lattice or
  interval partition, a cardinality, OrderMCMCBN's `structure_prior`; never a
  prior hyperparameter, flag or tuning knob -- where guessing would silently
  pick one for the user.
  Write every default in the C++ constructor signature and repeat the same
  value as `pybind11::arg("x") = v` (pybind11 takes no defaults from the C++
  signature); R recovers it through the named-argument constructor, which parses the
  signature and fills in whatever the caller omitted. Do NOT add a short
  delegating constructor to work around Rcpp -- Rcpp dispatches on ARITY
  ALONE, so a second constructor sharing an arity shadows the first, and a
  short one turns a named call into a positional one at a DIFFERENT
  parameter. A default that lives only in the pybind11 binding is a bug: it
  makes the argument optional in Python and mandatory in R.
- **A linear ODE is solved exactly, never integrated.** If the state equation
  is `y' = A(theta) y + b(theta)` with A and b constant in t -- use `ode::linear` /
  `ode::linear_sens` (`ode_linear.hpp`); `rk45` on such a system is a
  validator failure. The integrator's step-size error is a noise source that
  sits on the posterior and defeats NUTS, and in the stiff
  region it is wrong outright. Decide linearity FIRST, before any solver.
- **No hand-written Gibbs**: prefer existing blocks (`nuts_block`,
  `joint_nuts_block` -- handles real + per-slice POSITIVE/INTERVAL/
  ORDERED/SUM_TO_ZERO constraints -- `pg_logistic_block`, conjugate-Gibbs
  blocks, `bart_block`, etc.) over emitting a custom block from
  scratch. See `block_catalogue/index.md` for the full menu.
- **Block-selection priority** (TWO-PHASE, not a linear "first item wins"):
  **specialized / structural blocks claim what they match FIRST** (by
  applicability -- conjugate-Gibbs, `pg_logistic_block`, `bart_block`, `rjmcmc`,
  HMM, etc.; a genuine structural match ALWAYS outranks generic NUTS) ->
  **`joint_nuts_block` is the DEFAULT** for every continuous parameter left ->
  when a parameter is instead broken out into its OWN block and that parameter is
  a SCALAR, use `univariate_slice_sampling_block`, not a standalone `nuts_block`
  (no step size to freeze, no gradient to write) -> a standalone `nuts_block` is
  then only for a multi-dimensional group kept out of the joint block. See
  `codegen_priors.md` Sec.2b (authoritative).
- **No Mermaid PNG render**: see Sec.3 above.
- **`predict_at` is `const`**: never mutate MCMC state in
  `predict_at`. Use the mutable `predict_rng_` for any RNG advance.
- **Every generated `.cpp` carries a runnable `@example:<backend>` block
  in its header** for the chosen backend(s) -- a small single-chain DGP +
  `new()` + `step()` that `doc()` surfaces. It is part of the deliverable
  (like the license header), authored C++-demo-first and kept in sync with
  the standalone `int main()` (see `codegen_cpp.md` Sec.5 "Header `@example`
  block" + "Authoring order").
- **Output goes to `./generated/`** (or the user's specified
  folder): see Sec.2 above.
- **NEVER deliver code before ALL validation phases complete.**
  Writing the `.cpp` and runner to the output folder during the
  pipeline (so compile / L3 R1 / R2 / R3 can actually run) is NOT
  delivery. Delivery happens only after L1 + L2 + L3 R1/R2/R3 all
  pass, in that order, as reported by the validator subagent. While any phase is still running, do not phrase output as
  "done" / "ready" / "complete" / "the sampler compiles and the
  smoke test passes" in any way that suggests the work is finished.
  If the user asks "is it done?" the answer is "No -- [phase X] is
  still running."

---

## Quick orientation

You should now:

1. **Pop the mode-routing picker FIRST** (the first gate; see "Mode routing"
   above) when the user's intent is not already clear -- generate a sampler vs
   design a new block. Do this right after reading this file; do NOT pre-load
   any phase file (`codegen.md`, `block_design_skills/*`) before the mode is
   chosen, and do NOT just stop with a prose "what would you like to do?".
2. **Then follow the chosen flow.** **(b) Design a new block** -> load
   `skills/block_design_skills/00_flow.md`. **(a) Generate a sampler** -> its
   upfront-question BATCH (backend / class / folder / path) still WAITS for the
   model: if no model description has arrived, do NOT emit the batch and do NOT
   prompt for the model -- the routing picker is all that fires until the model
   spec is sent.
3. **Once the user sends the model description** (sampler branch), load
   `skills/codegen.md` and run its **Step 0 FIRST**: render the captured
   model back and fire the model-structure confirm gate. Only after that
   gate emit the upfront-question batch. Each
   question MUST be its own labeled-option block. Required format
   when using the markdown fallback (no structured-question tool):

   ```
   Which language for the ready-to-run example?
   (your sampler will be able to run from R, Python, and C++ either way -- this only picks the example)
   (a) R (default) -- a short .R script that runs + diagnoses the sampler
   (b) Python -- the same as a .py script
   (c) Both R and Python
   (d) C++ only -- just the .cpp and its built-in demo
   (e) Other / custom

   Class name (CamelCase)?
   (a) <a sensible model-derived suggestion> (default)
   (b) Other / custom

   Output folder?
   (a) ./generated/<ClassName>/ (default)
   (b) Other / custom

   Sampler engine?
   (a) Let codegen recommend after seeing the model (default)
   (b) MCMC for all parameters
   (c) Variational inference

   How many attempts in total (the first generation counts as 1) before I stop and report?
   (a) 5 (default)
   (b) 10
   (c) 20
   (d) Unlimited (opt-in)
   ```

   For the `AskUserQuestion` tool (Claude Code), the same questions
   go into one or two structured calls (the tool caps at 4 per
   call, so split across 2 calls).

   **Forbidden formats -- every one is a bug** (the user can't
   parse and can't pick by letter):

   - Prose paragraph listing the questions: [NO] "Please provide:
     runtime backend, output folder, class name, sampler engine,
     max attempts."
   - Comma-separated defaults: [NO] "Standing defaults are: R,
     ./generated/<X>/, <ClassName>, ./AI4BayesCode, let the
     workflow choose, 5."
   - Any phrasing where the user can't reply with a single letter
     per question.
   - Skipping any question and silently using the default -- every
     question must appear as a block; the user must explicitly
     pick.

   The user replies with the option letter for each question (or
   "Other: ___" for free text).
4. After the user answers, proceed phase-by-phase per Sec.1 above.

