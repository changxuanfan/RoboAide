# Resident models

The [resident model](../robocare/resident/body_model.py) and [household members](../robocare/resident/household.py) are passive simulated bodies. A request can refer to a caregiver and infant together. That does not make the infant a second agent or grant permission to move either person. The assigned opening determines the people and their posture.

The eight sparse shape corrections adjust hands and heads before fitting contact geometry. Replacing them with a generic body changes the geometry. When the mother holds the baby, support is modeled separately from the robot's own gripper. A visible overlap is not evidence of a stable grasp or permitted contact. Keep simulated contact history separate from conclusions about real human safety.

## Derived data

The openings in [`robocare/resident/data`](../robocare/resident/data), the contact shapes fitted to each body and the saved `room_state.json` of each room are measured once and stored. They come from internal tools that are not part of this repository. The simulator only reads them, and a run does not need the tools. The records are tied to one body mesh and one room layout. A changed body or layout is rejected or ignored, so edit them only together with newly settled poses.
