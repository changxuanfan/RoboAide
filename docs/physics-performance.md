# Measuring physics and device updates

Keep the 1 ms simulation clock fixed. Report elapsed time for a complete
backend step, including device updates. Separate scene construction, image
requests, inference and archive writes. Use the [developer probes](../accelerators/README.md)
for attribution. Use separate runs without probes for timing.

## Sampling and subscriptions

The scheduler checks physical inputs and timers at their authored deadlines.
An unchanged subscribed device may reuse its last result. A moving actuator,
running timer or open flow can require work even without a new command.

| Period at 1 ms | Examples |
| --- | --- |
| 1 tick | Clock, signal and time-critical physical feedback |
| 4 ticks | Fast mechanical inputs |
| 8 ticks | Nursery pail pedal linkage and its dwell timer |
| 10 ticks | Liquid field and common device updates |
| 20 ticks | Keypad feedback, washer, plant and wipes warmer |
| 50 ticks | Sound and heat fields |
| 100 ticks | Light field |

Use the binding table of the actual opening to count devices. The table
above describes scheduled periods. It gives no count of recomputations.
Test short pulses at different tick offsets, timer expiry, restore and
cancel events before changing a period.

## Where the time goes

* Track three counts per device class. A binding can be due, visited by the
  dispatcher and finally executed. Setup-only bindings have no runtime row.
  A cached result can still require reading inputs and publishing outputs.
  A reduction in calls alone cannot establish a latency improvement.
* Group steps by the simulation tick modulo ten, including the offset after
  settling or restoring. Keep the full series for the per-task P90. Report
  the medians for ordinary and tenth steps, P99, and the number of complete
  100-step windows over 100 ms. Reordering or dropping expensive samples
  changes the question.
* As a diagnostic, replace every tenth duration with zero and recompute
  the P90 over the original number of samples. If this exceeds the budget,
  even eliminating that entire phase would be insufficient with other steps
  fixed. This optimistic bound is never a performance result.
* For a sustained slowdown, capture the first new contact and trace the
  constraints from it. Record awake trees, affected degrees of freedom,
  constraint rows, island sizes and solver time. A shared support can keep
  several otherwise stationary objects in one active island. An inactive
  motor or a low speed alone cannot establish that it is safe to sleep.

## Changing a device

1. Retain its ordered slot and simulation period. Subscribe to every input
   that can affect the result. Fall back to normal execution when a source
   cannot be tracked. A subclass has to declare its own inputs.
2. Keep timers, continuous feedback, delayed transitions and commands live.
   A field can change without motion. Check both entry into and exit from
   activity, including the final zero output. Preserve mandatory force writes.
3. Test a short pulse, a held input, a deadline with no movement, two inputs
   in one period and restoration while idle. Run the same cases in a room
   and in HOME. Compare the public state and visual timeline as well as poses.
4. Keep any collision shortcut conservative. Preserve margins, gaps,
   speculative motion, rounding and pair ordering. Check the fallback on
   both sides of a threshold. Compare against the official engine using
   [the collision probe](../accelerators/check_collision.py).

## Comparing candidates

Use separate build directories and processes for each engine and revision.
Never overwrite a shared library while a process has it mapped. Record the
compiler, binary digests, assets, thread count and CPU affinity. Preload in
parallel, then time one backend at a time on the same physical cores.
Alternate the order and repeat in reverse before attributing small gains.

Replay identical controls. Check simulation time, warning counters, action
boundaries, sampled contacts, sensor data and device state. Treat startup
sleep diagnostics separately. A short replay can reject a candidate early.
A claim covering every task requires every task on the same final build.
