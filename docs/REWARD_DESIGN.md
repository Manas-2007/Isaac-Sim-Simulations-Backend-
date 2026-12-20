# Initial DQN reward design

| Term | Initial behaviour | Weight |
|---|---|---:|
| On black line | +1 while the robot reference point is inside the configurable line corridor | +1.0 |
| White surface | 0 line-presence reward; no dedicated negative white penalty | — |
| Forward progress | Positive reward for increasing arc-length progress along the ordered centreline | +1.0 (function scale 2.0) |
| Finish | +100 when the finish tolerance is reached | +1.0 |
| Off track | Ends the episode beyond 0.80 m from the centreline; no repeated white-surface penalty | termination |

The progress term is deliberately separate from the black-line term. Without it, a policy may learn to remain stationary on the line because it can collect the on-line reward repeatedly without completing the course. The progress reward should be measured and tuned, not increased blindly.

The first policy observations are simulator-ground-truth values: signed lateral error, sine/cosine of heading error, forward speed, and yaw rate. No IR/camera image or raycast result is included. This is a privileged simulation experiment and is not directly deployable on a physical robot without replacing the observation source.
