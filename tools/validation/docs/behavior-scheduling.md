# Can each room run on its own CPU?

For more completed episodes per hour, run independent simulations in separate processes. Give each its own model, mutable state, clock, random stream and output directory. To shorten **one** episode, identify reads that depend on earlier writes in the same step. Room names won't tell you.

## One light, two switches

In [S01-06](../../../benchmark/s01/tasks/s01-06/public.yaml), the resident asks for the night-light before the overhead lights go off. Preserving the order of the two switch events matters.

Freezing the bathroom while the robot stands in the bedroom can freeze the switch it operates. Reading all inputs before updating the switches can leave the lamp one update behind. Committing the writes in order won't repair a stale read.

Batch adjacent reads only while their inputs stay unchanged. For example, neighboring buttons can share a clock reading if no writer intervenes. Still read each joint: a held button accumulates time and a partially depressed one reports its travel. Before skipping a calculation, check for pending timers, commands, wake events and effects on the next reader.

## Check event delivery

Compare the reference and candidate at each physics tick. Include a short press that ends before the next periodic update, simultaneous switch transitions and a held control. Compare contacts, forces, ordered writes and displayed state. Restore a snapshot mid-press and repeat the release. Record CPU time separately for unchanged inputs and for moving controls.

[Timing controls](collision-and-timing.md) · [Back to validation](../README.md)
