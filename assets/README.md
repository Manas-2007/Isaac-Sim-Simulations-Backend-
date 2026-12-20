# Project assets

This folder stores local project assets that are not bundled into the ZIP.

Required before training:

- `Leatherback.usd` — exported robot-only articulation USD.
- `LineTrack.usd` — exported white board + black track USD, with its original coordinate transform preserved.
- `track_centerline.json` — generated from `/World/LineTrack/BlackLine` by `../tools/export_track_centerline.py` and visually checked.

The ZIP includes only a JSON template because the actual USD files belong to the user's local Isaac Sim project and are not available in this session.
