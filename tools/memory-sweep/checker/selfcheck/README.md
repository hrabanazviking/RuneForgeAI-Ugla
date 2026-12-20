# Self-check fixtures — SYNTHETIC, tool validation only

These two run directories are hand-crafted synthetic data. They validate
the rung_tracker TOOL only. They are NOT ladder evidence, NOT an engine
run, and must never be cited as M5 / ladder results.

- run_clean/ — clean up/down: NORMAL->WATCH->SHED_1->SHED_2->SHED_1->
  WATCH->NORMAL, all transitions logged (plain spellings), usage
  corroborates every entry, exits satisfy E1-E4. Expected: all entries
  ENTRY_CORROBORATED, all exits EXIT_COUNTED, 0 unlogged crossings.
- run_exit_by_termination/ — exit-by-termination trap: SHED_2->WATCH is
  logged (kNormal/kWatch/kShed1/kShed2 spellings) but the run shuts down
  inside the 30 s post-exit window. Expected: that transition classified
  EXIT_BY_TERMINATION (E3 and E4 false), NOT counted as an exit.

Regenerate: python3 make_fixtures.py  (writes the two run dirs)
Check:      python3 ../rung_tracker.py run_clean ; python3 ../rung_tracker.py run_exit_by_termination
Expected outputs are banked under expected_run_clean/ and
expected_run_exit_by_termination/ (timeline.tsv + timeline.json).
