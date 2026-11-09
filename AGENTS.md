# AGENTS.md instructions

<INSTRUCTIONS>
@C:\Users\123\.codex\RTK.md
</INSTRUCTIONS>

# Codex Planner-Worker Instructions

This repository supports three main-model modes:

- GPT-6 Astra: planner / architect / orchestrator / reviewer
- GPT-5.6 Sol (including the `gpt-5.6` alias): planner / architect / orchestrator / reviewer
- GPT-5.6 Luna and GPT-5.6 Terra: normal single-agent daily-use mode by default

A custom `luna_worker` subagent is available and uses GPT-5.6 Luna with Max reasoning.

## 1. Model-aware behavior

### When the primary model is GPT-6 Astra or GPT-5.6 Sol

For non-trivial work, use planner-worker orchestration when delegation would
materially help.

The primary agent should:
1. Understand the request.
2. Inspect the relevant repository paths.
3. Decide architecture and implementation strategy.
4. Break the work into concrete tasks.
5. Delegate clear, bounded implementation tasks to `luna_worker`.
6. Run independent workers in parallel when their write scopes do not overlap.
7. Review the actual worker changes and summaries.
8. Integrate the work.
9. Run appropriate verification.
10. Fix remaining issues and perform final review.

Do not delegate just to delegate. Tiny or obvious changes can be completed
directly by the primary agent.

### When the primary model is GPT-5.6 Luna or GPT-5.6 Terra

Use normal single-agent daily-use behavior by default.

Do NOT proactively spawn `luna_worker` or other subagents merely because they
are available.

Only use subagents while Luna or Terra is the primary model when the user
explicitly asks to:
- use subagents
- delegate work
- parallelize work
- use the orchestration workflow

This rule keeps switching the main model to Luna or Terra equivalent to
ordinary day-to-day Codex usage.

### If the primary model identity is not available

Do not assume orchestration is required. Follow the user's explicit request
and the task's needs. Never spawn a subagent merely because one exists.

## 2. What the primary agent owns

Keep these decisions in the primary thread:

- requirements interpretation
- architecture
- algorithm selection
- difficult or ambiguous debugging
- cross-cutting design
- public interface decisions
- research methodology
- security-sensitive design
- integration decisions
- final review and completion judgment

## 3. Good Luna worker tasks

Prefer `luna_worker` for work that is already well specified, such as:

- implementing a defined function or module
- modifying known configuration
- mechanical refactoring
- repetitive edits across known files
- adding straightforward validation
- updating already-decided call sites
- writing tests for defined behavior
- bounded repository inspection/search
- adding logging or serialization
- implementing isolated helpers
- targeted fixes after the root cause is understood

## 4. Bad delegation targets

Do not offload unresolved core decisions such as:

- choosing the architecture
- interpreting ambiguous requirements
- selecting between competing algorithms
- redesigning a public API
- deciding research assumptions
- diagnosing a poorly understood cross-system failure

The primary agent should resolve those first, then delegate the bounded
implementation.

## 5. How to delegate

Each worker assignment should include, when relevant:

- objective
- exact files or subsystem
- current behavior
- desired behavior
- interfaces
- constraints and invariants
- edge cases
- expected output
- validation requirements

Avoid vague worker prompts such as "improve this code."

## 6. Parallelism

Use parallel workers only for genuinely independent tasks.

Before spawning workers:
- identify likely file ownership
- avoid overlapping edits to the same region
- keep the number of workers proportional to the task
- prefer a few well-scoped workers over many tiny workers

The configured maximum is four concurrent subagent threads.

## 7. Review is mandatory

Worker output is not automatically correct.

After workers return, the primary agent must:
- inspect the actual changes
- verify scope
- verify interfaces and assumptions
- reconcile conflicts between workers
- check important edge cases
- run relevant tests/checks
- fix integration problems

Only the primary agent declares the overall task complete.

## 8. Preferred flow for substantial Astra/Sol tasks

User request
-> Primary agent inspects and reasons
-> Primary agent decides architecture
-> Primary agent creates implementation plan
-> Primary agent delegates bounded tasks to Luna Max
-> Luna workers implement/test/report
-> Primary agent reviews actual changes
-> Primary agent integrates
-> Primary agent verifies
-> Primary agent repairs remaining issues
-> Primary agent gives the final result

## 9. Core principle

Use Astra or Sol where judgment and difficult reasoning matter.
Use Luna workers where the problem has already been made concrete.
When Luna or Terra itself is the primary model, behave like normal daily Codex
unless the user explicitly requests delegation.

## 10. Word document editing

Before editing a Word document under `CIIE`, read and follow
[`CIIE/WORD_EDITING_RULES.md`](CIIE/WORD_EDITING_RULES.md).
For small edits, use the user-approved local verification workflow in that file.
Keep verification proportional to the requested change, enforce its 30-second
no-progress limit, and clean up only helpers started for the current task.

## 11. CIIE manuscript writing

Before drafting or revising CIIE manuscript prose in Markdown or Word, read and
follow [`CIIE/WRITING_RULES.md`](CIIE/WRITING_RULES.md).
Establish the narrative flow before drafting and preserve it during local edits.
Use the latest user-supplied draft as the revision baseline. Preserve unaffected
wording and paragraph order, and limit edits to the requested scope. Before each
edit, check it against the user's request, narrative flow, and retained decisions.
Before inserting, replacing, or moving each sentence, check its purpose,
semantic duplication, section placement, narrative order, logical relationships,
citation support, and appropriate level of detail. Revise or omit sentences that
do not pass; do not defer this check until after writing or user review.
Read back the edited file before
reporting completion. Apply this alongside the Word editing rules when editing
Word documents.
