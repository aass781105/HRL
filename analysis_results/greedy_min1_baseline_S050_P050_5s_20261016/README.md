# Original S50/P50 HRL with single-job Greedy admission

Five new Baseline simulations, seeds 1-5, compared with five cached original HRL cases. Use the original HLPPO_baseline_S050_P050_bufP.pth, not the min5 checkpoint. HRL_MAIN, 160 arrivals, per-arrival deterministic decisions, referencePPO, CPU, one Torch thread, Greedy OP relocation 50x50. No training, Gantt or YAML changes.

Test-only Greedy selector takes exactly one buffer job with the smallest tail slack, regardless of sign, preserving buffer order for ties. Empty buffer returns no job. The same override governs the action mask and actual release; PPO and HOLD remain unchanged. This is frozen-policy deployment ablation, not retraining or fixed action replay. All actual Greedy calls record pre-release machine-tail reference, selected ID and slack.

Historical core differences are accepted only if reversing the exact optional-selector patch IN MEMORY reproduces the historical raw file hashes. No source files are reverted. Checkpoint and environment hashes must match; current input hashes are also retained.

SC=.001*ASD+.1*Flip+2*MCh; P=.5*MK+.5*TD; OBJ=.5*SC+.5*P. All raw metrics and cross-weight objectives are retained. Tables use mean(population std). Paired deltas are new minus old; positive improvement means lower OBJ. Requested and executed action counts, final forced release and terminal cleanup are separate.
