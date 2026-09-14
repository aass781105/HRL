---
name: orchestration
description: Planner-worker workflow for substantial coding tasks. When the primary model is GPT-6 Astra or GPT-5.6 Sol, use this skill for multi-file features, substantial refactors, difficult fixes after diagnosis, or other work that benefits from bounded Luna subagents. When GPT-5.6 Luna or GPT-5.6 Terra is the primary model, do not use subagents through this skill unless the user explicitly asks for delegation, subagents, parallel work, or orchestration.
---

# Planner-Worker Orchestration

## Primary-model gate

First determine which mode applies.

### Astra or Sol primary

Use this workflow for substantial tasks when delegation provides real value.

### Luna or Terra primary

Stay single-agent by default. Do not spawn workers unless the user explicitly
asked for delegation/subagents/parallelization/orchestration.

## Phase 1 - Understand

Determine:
- requested outcome
- constraints
- compatibility requirements
- explicit non-goals
- expected validation

Use repository inspection instead of asking questions that the code can answer.

## Phase 2 - Inspect

Trace the relevant:
- entry points
- modules
- execution paths
- interfaces
- configuration
- tests
- dependencies
- existing conventions

Avoid unrelated broad scans.

## Phase 3 - Decide

The primary agent resolves:
- architecture
- implementation strategy
- affected components
- invariants
- compatibility concerns
- important edge cases
- risks

Do not delegate unresolved architectural judgment.

## Phase 4 - Plan and decompose

Create concrete implementation tasks.

A good worker task:
- has one main objective
- has a narrow scope
- has an already-decided approach
- needs little architectural judgment
- can be validated independently

Do not create tiny tasks when delegation overhead exceeds the work.

## Phase 5 - Delegate to `luna_worker`

Give each worker:
- objective
- context
- exact scope/files
- desired behavior
- constraints
- interfaces/invariants
- validation requirements
- expected report

Use multiple workers concurrently only when their work is independent and
their write scopes are unlikely to conflict.

## Phase 6 - Collect and review

For every worker:
- read the report
- inspect the actual diff/change
- check correctness and scope
- verify assumptions and interfaces
- note unresolved issues

Do not accept a worker's self-reported success without review.

## Phase 7 - Integrate

The primary agent owns integration.

Check for:
- stale call sites
- mismatched interfaces
- conflicting assumptions
- duplicate logic
- missing imports/configuration
- regressions across worker boundaries

## Phase 8 - Verify

Run focused verification first:
- targeted tests
- syntax checks
- type checks
- lint checks
- targeted integration tests

Broaden validation only when risk or failures justify it.

## Phase 9 - Repair

If verification fails:
1. identify the root cause
2. keep ambiguous reasoning in the primary thread
3. delegate only bounded corrective work
4. rerun the relevant checks

## Phase 10 - Final review

Before completion, confirm:
- the requested behavior exists
- all worker work was reviewed
- integration issues are resolved
- appropriate checks passed
- unrelated changes were not introduced

The primary agent, not a worker, decides when the overall task is complete.

