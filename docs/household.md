# Resident models

The [resident model](../src/robocare/resident/body_model.py) and [household members](../src/robocare/resident/household.py) are passive simulated bodies. A request can refer to a caregiver and infant together. That does not make the infant a second agent or grant permission to move either person. The assigned opening determines the people and their posture.

The eight sparse shape corrections adjust hands and heads before fitting contact geometry. Replacing them with a generic body changes the geometry. When the mother holds the baby, support is modeled separately from the robot's own gripper. A visible overlap is not evidence of a stable grasp or permitted contact. Keep simulated contact history separate from conclusions about real human safety.
