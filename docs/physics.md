# Physics

The room is simulated with MuJoCo 4.0.1. This page lists the settings, explains what the room's own step function adds to the
engine and why, and states what the simulation does not do well. The code is in `roboaide/physics/`.

## Engine settings

Set in `roboaide/physics/model.py`.

| Setting | Value | Reason |
|---|---|---|
| Time step | 2 ms | 1 ms gives the same results at half the speed; 4 ms makes sub-gram spring parts and stiff position actuators diverge |
| Integrator | `discrete` | Needed for the elasticity of flexible bodies; contacts and joint limits are treated implicitly |
| Friction cone | elliptic | Slip angle error 0.04 degree; with the pyramidal cone 0.3 to 1.5 degree, and grasps slip |
| `impratio` | 30 | Creep of a loaded resting body is inversely proportional to it; at 100 grasps show false sideways sliding |
| Solver | Newton, 100 iterations, tolerance 1e-15 | With 1e-8 the solver stopped early and the force on gram-scale parts jumped from step to step |
| Default contact | `solref 0.005 1.5`, `solimp 0.99 0.999 0.001 0.5 2` | A 5 cm drop sinks 0.47 mm at most; over-damped, so a dropped object is at rest within a second |
| Joint limits | 5 ms, damping ratio 1.5 | A door swung to its stop overshoots 0.3 degree |
| Predicted contacts | on (`speculative`) | See below |
| Sleeping | on with a real robot | Resting bodies are skipped; one thread and several threads give bit-identical results |
| `margin`, `gap` | not used | Bodies would hover at the margin |

Movable objects use `condim` 4 or more, so that a pinched object does not swing down under its own weight.

### Materials

Every geom has a material (`materials.py`). The material gives the friction coefficients and one of four contact classes.

| Class | Used for | Time constant | `solmix` |
|---|---|---|---|
| hard | ceramic, glass, metal, stone, wood, hard plastic, cardboard | 5 ms | 1 |
| rubber | rubber, soles, silicone, leather, skin | 8 ms | 3 |
| soft | cloth shells, soft plastic | 10 ms | 5 |
| cushion | foam, mattress, seat pads, pillows | 20 ms | 10 |

When two geoms touch, MuJoCo takes the larger friction and mixes the contact parameters by `solmix`: the softer side dominates,
as two elastic bodies in series do. A few surfaces set `priority` 1 so that their own values are used (the bed deck under the
mattress, glide pads, wheels). Objects lighter than 35 g use a slightly stiffer contact with a very high `solmix`, and free bodies
lighter than 100 g get a floor on their rotational inertia; without these, gram-scale parts are pushed around by solver noise.

## The step function

`physics/step.py` replaces `mj_step`. One step is:

1. decide whether predicted contacts are needed in this step;
2. `mj_step1` (positions, collisions, velocities);
3. regulate the friction of sliding contacts (the friction cap);
4. contact hooks registered by other modules (the resident's skin, cloth);
5. gyroscopic correction for small spinning objects;
6. `mj_step2` (forces, constraint solve, integration);
7. record the normal forces for the next step.

### Predicted contacts

With `speculative` on, the engine adds a contact before two surfaces touch whenever they would pass through each other within the
step, and gives it an effective distance such that the solver stops the approach within that step. Without it thin things are
passed through: of 6,520 test cases (every kind of object thrown at a 5 mm shelf and at the floor at 1 to 6 m/s, and a 20 mm
hard ball thrown at its thinnest part) 553 pass through, in 216 of 352 kinds of object. With it, 24 cases in 6 kinds.

A smaller time step is not a substitute. At 1 ms and 0.5 ms more cases pass through (39 and 150 with predicted contacts on),
because stopping a body takes the contact's time constant, not one step, and the engine predicts less often when a step moves a
body less.

Predicted contacts cost time, so the step function switches them on only in steps where some pair is moving fast enough to need
them (`spec_needed`): half the thinnest half-thickness per step.

### The friction cap

An object's collision shape is usually many convex pieces. Each piece that touches the support forms its own contact, and the
engine's friction constraint acts per contact. The result is too much friction while sliding is being stopped, in a way that
depends on how the shape was cut: a 1 kg box cut into 4, 10 or 30 pieces coasts 1.7, 4.5 or 13 times the correct distance when
the per-contact bound is estimated per piece, and stops dead when it is not bounded at all.

The cap gives every sliding contact a friction damping such that the deceleration it asks for does not exceed what Coulomb
friction can deliver to the whole object: the sum of mu times normal force over all contacts of the object's kinematic tree,
divided by the tree's mass, times 2 (`CAP_KAPPA`). The sum is a running average over 20 ms (`CAP_TAU_N`). Contacts slower than
1 mm/s (`CAP_V_STICK`) are left to the engine, so static friction is unchanged. The cap only ever softens.

**Predicted contacts are an exception.** A predicted contact carries a normal force of tens of kilonewtons for one step. If the
cap softens its friction, that force acts with almost no tangential resistance: an eyeglass case falling askew into a wastebasket
threw the 600 g basket (25.8 J in one step). The cap therefore leaves a predicted contact alone when an object lighter than 5 kg
takes part in it (`CAP_SKIP_MAX_MASS`). It keeps regulating predicted contacts between heavy objects and the room: when a 14 kg
machine lands on one of its own casters or knobs, the engine's full friction on that predicted contact flings the small part
about its own joint, and the softer friction prevents that.

| | Cap on every contact | Cap leaves predicted contacts with a light object alone (current) |
|---|---|---|
| Energy gained in the wastebasket case, from the identical state before it | 33.6 J in three steps | 0 |
| Oxygen concentrator, 32 drop cases | none diverges | none diverges, identical results |
| Pass-through cases of 6,520 | 21 | 24 |

### Gyroscopic correction

For a free body the engine adds the exact derivative of the gyroscopic force only when the body has no jointed parts. A small
object with a joint (a remote control with buttons, nail clippers, glasses with hinged temples) that spins fast gains energy from
the explicit treatment. For free trees with joints, lighter than 5 kg and spinning faster than 5 rad/s, the step function applies
the implicit correction itself.

### Checkpoints

A checkpoint (see [running.md](running.md)) wakes every sleeping body and recomputes the derived quantities, so the room that goes
on and a room restored from the checkpoint hold identical state. An episode resumed from a checkpoint is bit-identical to the
uninterrupted one; this is tested for all four robots in the full room (`tests/unit/robots/test_resume_in_room.py`). Because waking
changes what the next steps compute, the moments at which checkpoints are taken (the end of a tool call, five simulated seconds
apart) follow from the simulated time alone.

### Devices and sleeping bodies

The engine does not notice a changed model parameter, so a sleeping body would not react when a device releases a brake, lets a
catch go, switches a collision or moves a spring's rest position. When a device writes such a value and the body it acts on is
asleep, the whole room is woken once. When that body is awake nothing else is woken: it computes the next step with the new value,
and what touches it is awake with it. An air conditioner moves its louvre in small steps for three seconds; waking the room at
each of them would keep the whole room computing for that long.

## What the simulation does not do well

- **Impacts sink in.** A contact is a critically damped spring with a 5 ms time constant. A body hitting a surface sinks about
  2 mm per m/s of impact speed for a few milliseconds. A 12 g cork flicked at 3 m/s dips 14 mm into the table and comes back.
  Dropped from 0.3 to 0.5 m onto a 12 mm board (2.4 to 3.1 m/s), the movable objects sink 5 mm at the median; cloth,
  soft packs and cushions sink 12 to 24 mm before they come back.
- **No bounce.** Hard things do not rebound; real ceramic and metal have a restitution of 0.2 to 0.5.
- **One friction coefficient.** Static and kinetic friction are equal and do not depend on speed, pressure or moisture.
- **Resting depth does not depend on weight.** Mattresses and seat pads do not give under load.
- **Very thin shapes.** Collision shapes thinner than 1 mm are unreliable; a 0.3 mm card dropped from 20 cm passes a 5 mm board.
- **A thing that lands corner first can pass a thin plate.** It sinks deeper than a thing landing flat, about 3.4 mm for every
  m/s, and once its corner has come out under the plate it is pushed on through. A 7.5 mm bar of chocolate dropped corner first
  onto a free 12 mm board sinks 8 mm from 0.3 m and 13 mm from 0.4 m, and goes through from 0.5 m (3.1 m/s) and from 0.6 m; the
  wheelchair's cushion dropped the same way from 0.5 m ends with a corner 10 mm inside the board. Smaller steps do not change
  this (with every step cut in four the bar sinks 10.7 mm from 0.5 m and goes through from 0.8 m): it is the softness of the
  contact, not the step. What helps is thickness under the plate, so thin supports are thicker than they look where there is
  room: the 3 and 4 mm bottoms of the desk drawers have 15 and 18 mm of collision shape underneath.
  The 9 mm top of the bedside table has 25 mm underneath in the same way, and the 23 mm top of the shoe bench 12 mm (as much as the things in its drawer leave).
  In the room itself (`tests/stress/room.py`: 173 kinds of object dropped on 20 supports, 8,961 drops): from 0.5 m and from 1 m
  nothing passes a support or stays inside one. From 1.5 m (5.4 m/s) one kind does, a 20 g spool of thread: it goes through the
  desk's 29 mm top and ends 26 mm inside the top of the shoe bench. The kinds that passed real supports from 1 m or less are not
  in the room: seed shells of 0.05 g, a 3 mm emery board, a 0.4 g shirt button, the bar of chocolate.
- **Creep.** A body resting under a sideways load creeps until it falls asleep: about 0.001 mm/s for ordinary objects, up to
  0.5 mm/s for a light object (under 35 g) lying on an edge, and 0.2 mm/s for a book leaning in a stack. With sleeping on these
  come to rest within a second and move again only while something else in their contact group is being moved. The resident in bed
  is part of the bed's contact group: while a robot touches the bed or anything on it, his head creeps about 0.7 mm per minute when
  he is half reclined (0.2 mm lying flat); left alone, the group sleeps and he does not move at all.
- **Light parts are heavier than real.** Some gram-scale parts carry more mass or inertia than the real thing, for stability.
- **Cloth is rigid shells and proxies**, apart from the pieces modelled as flexible bodies. Liquids are quantities, not fluid: a
  volume per vessel, a volume per wet patch. The picture shows them as a level in the vessel (drawn as a cylinder, not slanted
  when the vessel is tilted), a film where spilled and a straight stream while pouring.
- **Heavy things landing on their own small parts.** Predicted contacts stop the whole object within one step through whatever
  touches first. The oxygen concentrator (14 kg, with casters, a knob and a 24-segment power cord) has little margin here: in its
  drop tests joints overshoot their limits by up to 5.5 times the tolerance, and changes to the contact handling have made
  single cases diverge. If the engine reports a numerical failure the episode ends with `sim_unstable` and is void.
- **Small light things pushed fast.** The exception for predicted contacts (see the friction cap) has a cost: for a few seconds an
  object can have some contacts regulated by the cap and some not. About ten kinds of small object (nuts, a jujube, an apple core,
  a tube of ointment, a pencil) regain 0.5 to 1.5 times their kinetic energy once while rolling after a hard push; a pencil shows
  12 times, and a paper print slides 1.4 m. Without the exception these do not occur, but the wastebasket case above does.
- **Slamming.** Every limited joint was driven against both stops three times with up to 60 N or 10 N·m. Two things came out.
  A door of 1.9 kg (the desk's) that reaches its closed stop faster than about 14 rad/s (4 m/s at its edge, beyond what the robots
  can do) is thrown back with a large gain of energy, and the engine reports a numerical failure; at 14 rad/s and below nothing
  happens. A light lid (the glasses case, the hearing-aid case) that is slammed shut at 10 to 20 rad/s while pushed with
  0.75 N·m (8 times the torque of the glasses case's own spring) overshoots its stop by 3 to 11 degrees, wedges in the box and
  comes back at about half a degree per second. The glasses case closing by its own spring (10.8 rad/s) overshoots 0.4 degree
  and ends closed; pushed slowly with 0.75 N·m it stops at the limit.
- **Three objects without self-collision.** The parts of one object normally collide with each other, except the pairs listed per
  object in `benchmark/s01/data/selfcollide.json`. The mop, the mop bucket and the folded walker's locks are not in that table: their
  own parts do not collide with each other and are held by their joints alone (building these tasks prints a warning saying so).
- **Round things roll for a long time.** A lamp or a pail lying on its side rocks and rolls for more than six seconds after a
  drop; its energy only falls. Rolling resistance is one small coefficient.
- **Tilting the room by 15 degrees** (a stress test beyond the 10 degrees the room is required to survive) still produces an
  occasional small energy gain (4.5 J on a tray in one of four directions).

## Lessons behind the collision sets

Durable findings from building and stress-testing the scenes. They explain choices in the collision sets and the test tools; read
them before changing a physics parameter or a collision set.

### Thin, overlapping collision hulls

At the 2 ms time step a falling object travels about 11 mm per step at 5.4 m/s. When a body's collision set is several thin hulls
that interpenetrate each other (a crumpled towel, a folded garment), an object can enter it 5-9 mm deep in one step and touch
several hulls at once whose contact normals disagree. The solver then produces forces of the order of 100 kN and adds energy: a
corn cob dropped on a tea towel gained 123 J.

What works: fewer hulls that do not overlap each other, each thicker than the per-step travel, with the look unchanged.

The same mechanism makes seams dangerous on faces things land on (seat tops, shelf boards, table tops): an object landing on a
seam between two pieces can be pushed by both. A landing face is one convex piece, or pieces whose seams lie only on edges and
undersides. A change to a support is proven with a grid of drops over its whole landing face, before and after.

### Why not `margin = gap` on free objects

Setting a margin with an equal gap makes MuJoCo detect contacts early without applying them until touch, which sounds like a cure
for the deep entries above. It is not: the included gap contacts still apply soft-contact damping before the bodies touch, so a
falling object slows down at a distance. That is a force without contact, and it would also act between gripper fingers and the
object they approach. Applied to all geoms, the drop rounds fail outright. Seams are fixed in the geometry instead.

### The snapshot reset undoes model edits

The drop and stress tools restore each room from a snapshot at the start of every round: the full MuJoCo state and every room's
Python state, so each round starts from the same clean state and any finding replays alone. The reset restores `MjOption` and the
geom arrays too. A change made to the model once after the build (an ablation, a changed friction, a disabled pair) is therefore
silently undone by the next round. Apply such a change after each reset, or put it into the asset or the build.

### Light items in contact

- Energy is judged per contact island, not per body. A light body struck by a dropped object gains energy legitimately (spoons,
  balls and bags were most of the early "energy" findings). The test is: an island's kinetic plus gravitational energy may not
  exceed its own highest value over the last 0.1 s by more than max(0.1 J, 2 % of its kinetic energy). Soft contacts store energy
  at impact and return it 3-15 ms later, so a step-to-step comparison reads that return as a gain.
- "At rest" needs angular speed as well as linear speed. A thin disc (a 4 mm bingo chip) can roll on its rim like Euler's disk at
  12-18 rad/s while its centre barely moves; judged only on linear speed, it reads as sunk 1.4 mm into the table. A body still
  turning at the end of the settle window is reported as not settled, not as sunk.
- Thin, fast bodies can pass through thin boards (a 4 mm chip through an 18 mm board when dropped from 1.0-1.5 m, in 4 of 12
  orientations). That is a limit of discrete collision detection, not a fault of the support, and it is counted separately when a
  support change is judged.
- Objects stop by physics alone: no custom velocity zeroing or freezing. Only MuJoCo's own sleeping puts resting bodies to rest.
