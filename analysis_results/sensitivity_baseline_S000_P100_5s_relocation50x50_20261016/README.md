# S0/P100 supplemental evaluation

Five new Baseline simulations, seeds 1-5, using the completed S000/P100 bufP checkpoint trained with buffer reward zero. HRL_MAIN, 160 arrivals, CPU, deterministic upper/lower selection, per-arrival evaluation, referencePPO, Greedy tail slack < 0, at most five jobs, OP relocation 50x50. No minimum-five admission override, retraining or Gantt output.

Environment hashes match the historical sensitivity test. SC=.001*ASD+.1*Flip+2*MCh; P=.5*MK+.5*TD; configured OBJ=P. All five cross-weight objectives are retained. Summary tables use mean(population std); action counts are requested choices, with executed actions, final forced release and terminal cleanup separately retained. Historical HRL and reference simulations were not rerun or overwritten.
