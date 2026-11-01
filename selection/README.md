# Trajectory intent extractor

`traj_intent.py` maps a 64-point, 10 Hz ego-frame `(x,y)` or `(x,y,z)` future plus current speed in m/s to the required `long`, `lat`, `yield`, and `cause_entities` fields. Positive lateral offset means left. Thresholds match the supplied Student D starting implementation; they have not been calibrated on dataset futures.

The extractor returns `MAINTAIN` for a stationary future when current speed is zero. This differs from Student B's reported STOP rule. The owners must agree before using these labels to regenerate splits. The extractor sets `yield` false and `cause_entities` empty because trajectory geometry cannot identify either.

`review/synthetic_examples.png` and its CSV show eight synthetic trajectories and provisional outputs. They are for interface review, not human validation or dataset results. Real trajectory examples, the 30-example review, and candidate labels require authorized dataset futures and ego speeds.

Run `python -m unittest tests.test_intents -v` from the repository root.
