# A camera that can see the action

A 30 fps movie, a 5 Hz stream of observations and the simulation clock answer three different questions. Time a production render in seconds per output frame. Time observations from scheduled release to **usable image bytes**. Report physics speed as simulated seconds divided by elapsed wall seconds, including the behavior and checkpoint work you actually use.

## Measure the delivery clock

```sh
python tools/cadence.py examples/observations.csv --hz 5 --slots 6
```

Use one monotonic clock for the whole trace. [Example CSV](../examples/observations.csv):

| Field | Meaning |
| --- | --- |
| `slot` | Consecutive release number, starting at 0. Keep a row even if nothing was submitted. |
| `state_id` | Unique simulation sample identifier, not an image hash. A stationary scene can legitimately emit identical images. |
| `source_ms` | Wall time when that state became available, relative to the first scheduled release. |
| `ready_ms` | Wall time when the consumer could use the reply, relative to the same origin. |

Leave the last three fields empty for skipped slots. The checker expects one ordered stream. At rate `r`, period `T = 1000/r` ms, a slot counts only if the state ID is new, `ready_ms - slot*T <= T`, and `ready_ms - source_ms <= T`. It counts skips in the denominator. The largest gap is between consecutive eligible replies; check the first and last reply times as well. A fresh state sampled late cannot rescue a missed deadline.

In one 854×480 EEVEE actor replay, 206 of 208 slots met the 3 Hz schedule. That is 2.97 eligible replies per second, with a longest gap of about 827 ms. The two misses spent over 318 ms each in draw plus blocking readback; the remaining processing took under 5 ms. Optimizing JPEG alone could not recover those deadlines. These were local replay measurements, not end-to-end robot performance.

## Check the image separately

- **Return to a room.** Keep an uninterrupted fixed-view reference. Leave the view, then return several times. Compare the first image and the settled images against matching states. In an Unreal nursery replay, retaining a separate view history cut mean JPEG luma error against the reference from 13.90 to 4.04 across 78 fixed-view replies. First-use error barely changed. This measures history on revisits, not a general reduction in noise.
- **Watch the outlet, not the display.** Compare a held button before the pump starts with the same button during flow. Keep the display and light constant. Examine the stream, the adjacent background and the first stopped frame separately. A bright rib on the back wall can look like running water. Time the first wet frame even if the dry scene is warm.
- **Check the physical scale.** At one delivery lens, less than 0.7 mm of float travel projected to roughly half a pixel. The mesh also had a closed cap in the float's path. A tighter lens alone could not see through it. Test line of sight first, then projection, then the compressed image. A full-tray flag is not a graduated measuring instrument.
- **Test mirrors with an off-screen target.** Move an asymmetric object visible only in reflection. Check its position and orientation against the reflected camera, then occlude it. A shiny surface can look convincing even when an off-screen object never appears.

Use diagnostic close-ups to find the defect. Repeat from the permitted robot camera before claiming the cue is usable. Match image timestamps to actual device state; scripted jets, labels and reflections illustrate an effect but cannot validate a live sensor.
