# Leatherback actuation mapping

The existing inspected DOFs are used as the first configuration:

| Function | DOF |
|---|---|
| Front-left wheel | `Wheel__Knuckle__Front_Left` |
| Front-right wheel | `Wheel__Knuckle__Front_Right` |
| Rear-left wheel | `Wheel__Upright__Rear_Left` |
| Rear-right wheel | `Wheel__Upright__Rear_Right` |
| Front-left steering | `Knuckle__Upright__Front_Left` |
| Front-right steering | `Knuckle__Upright__Front_Right` |

Initial dimensions are copied from the user's baseline controller: wheel radius 0.052 m, wheelbase 0.320 m, track width 0.242 m, and maximum steering 0.50 rad. These values were previously described as initial estimates and must be verified against the actual USD.

The action term commands all four wheel joints at a conservative fixed angular speed and computes left/right front steering targets with an Ackermann geometric approximation. Before training, validate at very low speed that the wheel directions and steering signs match the USD joint axes. If they do not, update the signs or joint mapping here. The original, separately working PD/Ackermann baseline remains unchanged.
