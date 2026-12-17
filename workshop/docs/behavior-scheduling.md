# Can each room run on its own CPU?

For more completed episodes per hour, run independent simulations in separate processes. Give each its own model, mutable state, clock, random stream and output directory. To shorten **one** episode, identify reads that depend on earlier writes in the same step. Room names won't tell you.

## One light, two switches

In [X04-08](../../benchmark/home/tasks/x04-08/public.yaml), light the bedroom entrance **before** turning off either overhead light or the mirror strip. Dimming on the same sample that first lights the entrance fails the [ordering check](../../benchmark/s04/services/x04_guard.py). The bedroom switch for the bathroom light belongs to the [bathroom behavior group](../../benchmark/home/behaviors.py) so the lamp can read both switches. The switches update every millisecond, the lamp every ten.

Freezing the bathroom while the robot stands in the bedroom can freeze the switch it operates. Reading all inputs before updating the switches can leave the lamp one update behind. Committing the writes in order won't repair a stale read.

Batch adjacent reads only while their inputs stay unchanged. For example, neighboring buttons can share a clock reading if no writer intervenes. Still read each joint: a held button accumulates time and a partially depressed one reports its travel. Before skipping a calculation, check for pending timers, commands, wake events and effects on the next reader.

## Measure the round trip

One CPU microbenchmark used 203 button and 131 latch [callbacks](../../roboaide/behaviors/devices.py) with synthetic positions. These are **mean microseconds per tick, not simulation timings**. Seven persistent processes received current positions and time through pipes. Timing included packing, synchronization, returning changed state rows, updating the parent's dictionaries and logging writes in order. No physics engine applied the writes.

| Input | Serial | Processes, full vector | Processes, sparse vector |
| --- | ---: | ---: | ---: |
| Still | 184 | 129 | 134 |
| Short presses and releases | 187 | 126 | 138 |
| Every position changes by 1e-9 per tick | 190 | 355 | 341 |

In the drift test, no spring or limit changed, but every travel or opening fraction did. Replies grew from 7 to 10,551 bytes per tick. In a separate test with one-byte signals, threads were slower than serial Python on CPython 3.13.18 with the global interpreter lock enabled. That comparison says nothing about native kernels that release the lock.

To repeat the comparison, use these button/latch counts for rooms S01–S06 and the shared group: `88/11, 10/44, 64/25, 3/17, 9/13, 12/9, 17/12`. Pulse selected devices every 50 ticks. Split 340 binary64 positions (including six handles) among timestamped packets, or send indexed nonzeros against a fresh zero baseline. Warm up for 50 ticks, then rotate execution order across six 100-tick blocks. Compare states and ordered writes every tick. Before changing the simulator, also verify same-step switch transitions, contacts, forces, safety decisions and checkpoint restoration against the serial run.

[Timing controls](collision-and-timing.md) · [Back to the workshop](../README.md)
