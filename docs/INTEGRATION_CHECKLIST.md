# Integration checklist — do these before training

- [ ] Export a Leatherback-only USD asset; do not point the robot spawner at the complete `myFirstX.usd` stage unless it truly contains only the articulation.
- [ ] Export the line-track USD and check it appears in an Isaac Lab environment.
- [ ] Export `track_centerline.json` from the currently authored `/World/LineTrack/BlackLine` geometry.
- [ ] Visually verify centreline ordering at every U-turn and crossing/nearby parallel section. The included nearest-neighbour exporter is a heuristic, not a guaranteed path reconstruction algorithm.
- [ ] Confirm `WHEEL_RADIUS_M=0.052`, `WHEEL_BASE_M=0.320`, and `TRACK_WIDTH_M=0.242` against the actual USD.
- [ ] Confirm all six exact DOF names exist.
- [ ] Run action-term test with 0.1 m/s or lower before setting the configured speed to 0.60 m/s.
- [ ] Verify steering sign: normalized `-1`, `0`, `+1` should produce left, straight, right (or update the sign mapping if the USD joint axes differ).
- [ ] Verify source-stage XY coordinates in the centreline JSON match the spawned track USD transforms and robot reset positions.
- [ ] Start with `num_envs=1`; only increase after a full stable episode.
- [ ] Confirm DQN observations are simulator ground truth and not sensor outputs.

## Notes about training design

- DQN requires a discrete action space. The MDP action term accepts one normalized continuous steering value, and `DiscreteSteeringVecWrapper` maps five DQN action IDs onto those values.
- Vehicle forward speed is fixed for the first training experiment. The agent learns steering only.
- White surface receives zero line-presence reward; it is not given a direct negative line reward. Off-track distance ends the episode. The small forward-progress term prevents a stationary policy from farming the on-line reward.
- The initial reset event samples a point along the line with small lateral/yaw jitter. This is not yet arbitrary open-field line-search. Curriculum expansion comes later.
