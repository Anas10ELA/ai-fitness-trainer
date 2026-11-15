Tests kept for history only; pytest does not collect them.

counter_v8_tests.py: written for the angle-threshold counter (counter.py v8).
counter.py was later rewritten (v9, ST-GCN state machine) and is no longer imported
anywhere; the live counter is dl_engine._RepCounterFSM, tested in
tests/test_rep_counter_fsm.py. Moved here 2026-11-10 because the file could not even
be imported (it needs names that no longer exist).
