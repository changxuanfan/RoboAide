# The household people: hand-over support, receive postures, openings

For authors of task cards and openings (the tasks of s02-s06 end with an interaction with a person). The household
is four people, the same person in every room:

| person | body | where | built by |
|---|---|---|---|
| `old_person` (the old person) | the s01 care_room resident (82 y, 70 kg), in his s01 care_room wheelchair | s01 care_room, s04 care_bathroom, s02 kitchen_dining dining table, s03 living_foyer living room | `roboaide.resident.resident_in_home.make_old_person` (s01 care_room's own body and published contact shapes, read only) |
| `mother` | 45 y, 56 kg; also the carer | s06 nursery always, s05 child_room optional, s02 kitchen_dining/s03 living_foyer only where a task needs an able adult | `household.make_member("mother", prefix)` |
| `child` | 8 y, 25.5 kg | s05 child_room, living room | `household.make_member("child", prefix)` |
| `baby` | 8 months, 8 kg | s06 nursery | `household.make_member("baby", prefix)` |

One name per person everywhere (code, data keys, record keys, file names, prose): old_person, mother, baby, child (NAMES);
the body's facts (age, sex, height, mass) are in its data (household.ROLES), not in its name.

## 1. Hand sites

Three named frames per hand, on the hand body `wrist.L` / `wrist.R`, derived from each body's own rest anatomy (so they scale from
the baby to the old person). Axes of all three: z out of the palm, x towards the finger tips, y = z x x (across the palm).

| site | where | size |
|---|---|---|
| `palm.<side>` | palm centre on the palm surface: halfway from the wrist crease to the knuckles, between the eminences, at the level of the palm pads | sphere, 6 mm (adult) |
| `grasp.<side>` | axis of a cylinder held in a power grasp: at the knuckle line, one grasp radius (0.3 palm widths, about 2 cm) out of the palm | sphere, the grasp radius |
| `receive.<side>` | open-hand receive zone: a box from the wrist crease to the finger tips, 1.5 palm widths across, from 12 mm below to 90 mm above the palm surface (adult; scaled by hand length / 0.19 m) | box half extents |

API (`roboaide/resident/handover.py`):

```python
from roboaide.resident import handover
S = handover.sites(h)            # {"palm.R": {"pos": (3,), "mat": (3,3), "size": (3,), "kind": "palm"}, "grasp.R": ..., "receive.R": ...}
n = S["palm.R"]["mat"][:, 2]     # palm normal (world); palm up when n[2] is near 1
```

`sites()` works for every body, including the old person, whose model is never changed (it composes the stored wrist-local frames with
the wrist body's pose). Members also carry them as MJCF sites `<prefix>hand_palm.R` etc. (group 5, invisible, no mass, no
contact), so `data.site_xpos` works too.

## 2. Success predicates

All take `(model, data, h, ...)` and an object given as a body name (its whole subtree counts). Each returns a dict with `ok`
and the measured values: put the dict into the task's log, and the `ok` into the success condition.

| predicate | passes when | typical end state |
|---|---|---|
| `resting_in_hand(m, d, h, side, obj, support_frac=0.5, speed_max=0.05)` | object's centre of mass in the receive zone, the hand (palm + fingers) carries >= 50% of its weight, speed < 5 cm/s | "cup resting in the old person's right hand" |
| `in_grasp_zone(m, d, h, side, obj)` | centre of mass inside the receive zone box | "towel placed into the carer's hand" (also while still held by the robot) |
| `held(m, d, h, side, obj, min_n=0.5)` | contact >= 0.5 N with the palm (wrist, metacarpals, palm pads) AND with at least one finger | "the child holds the bottle" |
| `within_reach(m, d, h, side, obj, r=0.4)` | centre of mass within r of the grasp site | "cup on the table within 0.4 m of his hand" |
| `within_arm_reach(m, d, h, obj, side=None, frac=1.0)` | centre of mass within the arm's reach from the shoulder (upper arm + forearm + wrist to grasp site); either arm | "within the carer's reach" (the baby's things) |
| `on_person(m, d, h, obj, parts=None, min_n=0.5)` | contact force between the object and the person (optionally only bones starting with `parts`) | "blanket resting on the baby" |
| `covering(m, d, h, obj, parts=("upperleg01", "lowerleg01"), frac=0.6)` | a vertical ray up from >= 60% of the parts' collision blocks meets the object first | "blanket covering the baby's legs" |

The baby has no receive pose: use `within_arm_reach(carer, obj)`, `on_person(infant, obj)` and `covering(infant, obj)`.

## 3. Receive postures

A receive variant is the base opening with the right arm posed to receive, palm up (`handover.palm_up`: forearm rotation and wrist
within range), and held by active tone (`handover.hold_arm`: shoulder girdle 150, shoulder 150, elbow 60, forearm rotation 10,
wrist 15 N*m/rad for the old person's size, members scaled by their tone scale; about 3 deg of sag under the arm's own weight). In the
settle the held arm keeps its posed spring zero (`body.extra_hold`). How the arm is placed (`household_poses.receive_arm`):

| how | arm | used by |
|---|---|---|
| `forward` | upper arm 25 deg forward of hanging, forearm level, held out in front | standing; seated without armrests; at the changing table |
| `armrest` | forearm on the armrest, the wrist 3 cm behind its front end, the open hand past it | glider, lap (carer holding the baby), wheelchair, sofa arm |
| `table` | forearm on the table top, the wrist 10 cm beyond the edge in front of the shoulder | the old person at the dining table |
| `side` | lying: the arm out on the mattress, about 30 deg from the trunk | the child in bed |

## 4. Openings

Members: `roboaide/resident/data/household_openings.json` (`household_poses.apply_member_opening(h, "<role>/<opening>", frame)`,
then `household.member_body` / `member_stepper`). The old person: `roboaide/resident/data/old_person_openings.json`
(`resident_in_home.apply_old_person_opening(h, "old_person/<opening>", frame=None)`, then `resident_in_home.old_person_body(model, data, h)`).

The old person's wheelchair openings are stored relative to his wheelchair (`wheelchair_frame_r`): put s01 care_room's `wheelchair` asset (prefix
`wheelchair`, raw placement) and `wheelchair_cushion` (prefix `wheelchair_cushion`) into the room where the task wants it, with
the asset's equalities, lock the brakes with `benchmark.s01.room.set_wheelchair(model, data, "parked")` (it moves the brake
levers' reference, so it must come before), and `apply_old_person_opening` sets the wheelchair's other joints and places him in it. The record's
`furniture_at` gives where the small scene's table was relative to the wheelchair: place the room's furniture the same way.

For a room's own openings of the old person (s04 care_bathroom's shower seat and WC records), make arm variants in the room's small scene with
`resident_in_home.settle_variant(model, data, h, posture, arms={...}, head=None)` (add `resident_in_home.weld_xml(h)` to the scene's equality): it
poses the preset, settles with settle2 under his s01 care_room posture rules and returns a record to apply like a joints.apply_opening one.

### 4a. Carrying, held objects and the held-baby convention

- **Carrying.** A carer's `carry_arms` take `CARRY_K` (3x) the receive-arm tone and a finger tone floor `CARRY_FINGER_K`; while she
  carries, her ankles, knees, hips and trunk take `CARRY_LEG_K` (3x) their tone (with an 8 kg infant at her chest she toppled
  forwards over her toes at 1x). The stance balance (`_balance_stance`) puts the combined centre of mass (her and what she carries)
  over her feet, and the carried person or object moves rigidly with her (`_follow`).
- **Free objects of an opening** (`spec["objects"]`, `household_poses.object_xml(name)`, `Obj`): `hamper` is s06 nursery's basket
  (wicker_basket_flat): footprint 0.384 x 0.293 m, rim 0.119 m, 0.6 kg plus 0.72 kg of folded infant garments, frame at the centre of
  its underside, its long side across the mother. Its short walls have handle holes (11 x 3 cm, 8-11 cm up) under a rail to the rim,
  and sites `hamper_handle_l` (-0.181, 0, 0.108) and `hamper_handle_r` (0.180, 0, 0.108): s06 nursery's handle frames. standing_basket holds
  it by the handles: each hand palm up, fingers through the hole and curled round the rail (its grasp site on the rail centre,
  0.4 mm posed), handle_l in her left hand; the hands' grip on the handles is the held-object grip (two `hhgrip_hamper_wrist.*`
  welds, 50 N); contact carries the basket (person-basket normal force 32 N against its 13 N weight, the grip welds 0.3 N). The record of the person holding it has
  `objects: {name: [x y z qw qx qy qz]}` in the support frame; `apply_objects(scene, record, frame)` puts a scene's copy there. A room
  places its own hamper (same footprint and mass) at that pose. `check_scene` counts objects as furniture for penetration and reports
  how far each moved in the 5 s; the posture check (`kept`) covers objects too (`object_kept_mm`), so a basket that ends on the floor
  cannot pass.
- **The held-baby convention.** A carer's grip on the baby she carries is a soft, breakable
  weld (`hhgrip_<prefix><bone>`, `GRIP_SOLREF` "0.02 1") between her carrying forearm and the baby's pelvis: the hand and arm holding
  it, not a hidden pin. It releases for good when its force stays above `GRIP_BREAK_N` (50 N) for `GRIP_BREAK_S` (0.05 s) - a firm pull
  or a fall - and never while a settle weld holds anyone. It is made at the posed relative pose (`apply_grip`) and re-made from the
  published records the same way. The hand-over predicates are unchanged (they read hand contact). **Anyone stepping such a scene
  calls `household_poses.grips_step(model, data)` after every physics step** (the small scenes' stepper does). The same mechanism
  with the world as the holder is a seat anchor (`ANCHOR_BREAK_N` 200 N): floor_cross_sofa's pelvis resting on the rug.
  Deterministic: no hashing or set order is involved (tests/unit/resident/test_household_determinism.py).
- **Tuning tools.** `python -m roboaide.resident.household_poses make <opening> --pose-only --posed-view x.png` prints the posed
  numbers (key points, the smallest distance between the people and to the furniture) without physics; `--set NAME=<json>` overrides a
  module constant for one run (implies --dry).

## 5. Published openings and their checks

Every opening: drift <= 1 deg over 5 s, penetration <= 3 mm into furniture or another person, no hand clipping, rebuilt from its
record. Numbers are the published `check` (drift deg / deepest penetration mm).

The old person (`roboaide/resident/data/old_person_openings.json`; s01 care_room files byte-identical before and after every make):

| opening | where | drift | pen | notes |
|---|---|---|---|---|
| wc_table | s02 kitchen_dining P1 dining table (top 0.76 m) | 0.32 | 0.11 | table edge 0.205 m ahead of the wheelchair frame origin (the armrests stop 15 mm short) |
| wc_table_rx | s02 kitchen_dining P1 | 0.49 | 0.13 | right forearm lying on the table (wrist 0.18 m onto it), palm up (about 15 deg from up settled) |
| wc_table_both | s02 kitchen_dining P1 | 0.72 | 0.21 | both forearms on the table edge, hands flat |
| wc_vanity | s04 care_bathroom W1 vanity (counter 0.84 m) | 0.37 | 0.48 | knees under the counter, edge 0.093 m ahead of the frame origin; right hand on the counter edge |
| wc_vanity_rx | s04 care_bathroom W1 | 0.15 | 0.74 | right forearm on the counter, palm up |
| wc_coffee | s03 living_foyer beside the coffee table | 0.32 | 0.11 | coffee table's long side 0.10 m from his right wheel |
| wc_coffee_rx / wc_armrest_rx | anywhere | 0.31 | 0.11 | right palm up at the armrest front |
| wc_armrests | anywhere | 0.30 | 0.10 | forearms on both armrests, lap clear |
| wc_thighs | anywhere | 0.94 | 0.13 | hands on the thighs near the knees |
| wc_lap_up | anywhere | 0.91 | 0.12 | both hands palm up in the lap (fragile: see LAP_UP_CLEAR_M) |
| wc_forward_rx | anywhere | 0.28 | 0.14 | right palm up held forward at chest height |
| wc_cupped_rx | anywhere | 0.11 | 0.14 | right hand cupped forward above the lap |
| wc_grip_rx | anywhere | 0.99 | 0.12 | right hand forward above the lap, palm up, cradling (a mug); not an upright C grip, palm medial, which closes on no mug |
| wc_dress | anywhere | 0.13 | 0.12 | both arms forward, slightly raised (cardigan) |
| wc_bow | anywhere | 0.12 | 0.12 | head bowed, arms forward (apron) |
| wc_rims | anywhere | 0.84 | 0.10 | hands on the hand rims |
| sofa | s03 living_foyer sofa seat_0 | 1.00 | 0.50 | from his s01 care_room armchair opening |
| sofa_rx | s03 living_foyer sofa seat_0 | 0.80 | 0.09 | right forearm on the sofa arm, palm up |

Contact-shape fit (his published shapes as Body blends them, `resident_in_home.fit_report`, p98 inside / outside mm, limit trunk and limbs
15, hands and feet 10): s01 care_room's own published wheelchair opening measures limbs 16.1 / 12.5, torso 12.3 / 10.3, hands 7.6 / 3.5, feet
9.1 / 20.9 (shoe soles); the new openings measure limbs 15.6-19.7 inside, torso <= 16.4 inside and hands <= 7.5 - within 4 mm of s01 care_room's
own wheelchair opening - except wc_bow (torso outside 27.5 mm: the bowed neck is under-covered). No new fit was stored: his body
maps to s01 care_room's published file, which contact_body refuses to write; a posture-specific fit of his body would need a new store.

Members (`roboaide/resident/data/household_openings.json`):

| person | opening | drift | notes |
|---|---|---|---|
| mother | stand_rx | 0.10 | right palm up held forward |
| mother | glider_rx | 0.16 | right forearm on the glider armrest, palm up |
| mother | changing_rx (+ infant) | 0.43 / 0.92 | left hand on the baby, right palm up beside the pad at about 1.0 m |
| mother | kneel_mat | 0.08 | kneeling sitting back on her heels at the play mat (her own knee range 145 deg) |
| mother | sit_sofa_thighs | 0.55 | on the sofa, hands on her thighs, lap clear |
| child | stand_rx, stand_hook_rx, stand_arms_back | 0.24 / 0.47 / 0.28 | palm up forward; hook for a bag handle; arms out and back (cardigan) |
| child | sit_chair_rx, sit_chair_knees_up | 0.16 / 0.36 | palm up forward; both hands palm up on the knees |
| child | desk_both | 0.28 | forearms on the desk |
| child | bed_edge_rx, bed_edge_cupped | 0.44 / 0.56 | palm up forward; both hands cupped in the lap |
| child | bed_lying (remade), bed_lying_rx, bed_lying_sides | 0.42 / 0.30 / 0.33 | remade under his own ranges; arm out palm up; arms along the sides |
| child | kneel_rug | 0.24 | kneeling sitting back on his heels (fallback for cross-legged) |
| baby | mat_sitting | 0.55 | sitting in a U-shaped nursing pillow on the play mat (the room needs that pillow) |

Not achieved (no record): the child cross-legged (`floor_cross`: with his own ranges the pose exists, but a passive body has no
balance on its sit bones - it rolls back at -12 deg pelvis tilt and falls forward at -2 to +4 deg even with the arms braced on the
knees); `lap_rx` (with her right hand off the baby, the baby slides off her lap under every left-arm hold tried).

Hand-over tests (tests/unit/resident/test_handover.py; results in section 8 of the report / out/r3): a folded hand towel (0.20 kg) or a
wash cloth (0.20 kg, for cupped and children's hands) rests in the receive hand of every receive pose of the old person and the adults; a 0.25 kg
cup does not stay in any passive open or C-grip hand (no active grasp): hand cups and glasses over with a surface within reach
(`within_reach`) or keep them held until `in_grasp_zone`.

## 5a. More published openings and their checks

Checked 5 s from the record in a small scene (acceptance: drift <= 1 deg, penetration <= 3 mm, hand clip <= 3 mm, posture kept).

| record | what | drift deg | pen mm (furn / person) | hand mm | kept (head / pelvis mm) |
|---|---|---|---|---|---|
| mother/standing_basket | standing, s06 nursery's wicker basket (1.32 kg) carried by its two end handles at hip height (handle rails 0.92 m), arms a little forward; grasp sites 17 mm from s06 nursery's handle frames after settling; hamper moved 0.15 mm | 0.123 | 0.01 / 0 | 0.01 | 19 / 10; hamper settled 49 |
| child/floor_cross_sofa | cross-legged on the rug in front of the sofa (s05 child_room child ranges), hands on his knees; seat anchor (4a) | 0.596 | 0.14 / 0 | 0.01 | 10 / 0.6; legs 25 deg |
| mother + baby/glider_shoulder_rx | carer in the glider, the baby on her left thigh against her chest in her left arm (grip), her right hand free, palm up at shoulder height | 0.151 / 0.608 | 0.09 / 0.01; infant 0.56 / 0.01 | 0.0 | infant 51 / 130 |

Not achieved yet (the code and specs are in place, the records are not published):
- **standing_shoulder / standing_shoulder_rx**: the baby does not stay on her standing forearm. Forearm across or along under its seat,
  legs hanging, astride or spread, with and without the grip weld: either the seat does not rest on the forearm (thighs, fingers or a
  shin meet the arm first and the baby hangs on the grip, which then breaks above 50 N), or the hand meets a hanging shin. With leg
  and trunk tone x3 she stands with it. glider_shoulder_rx is the published seated fallback.
- **standing_hip**: the forearm does not get under the baby at her hip (her hanging upper arm is where the baby sits).
- **glider_shoulder** (both her hands on the baby): settles to 1.4 deg after 3 re-settles.

## 6. Posture library and opening-animation starts

Each opening is a posture family plus a placement. The person's pose is stored relative to what carries them (the wheelchair, the
seat, the floor), so one family serves many places: a wheelchair opening is valid at a table, beside a sofa, at a window or at a
door; only the furniture around it changes (the table variant also depends on the table height).

(Families, placements and plausible start -> end motions: section 7.)

## 7. Posture library

Status per opening: see section 6 (made, checked, published) - only published records can be applied.

### The old person (the s01 care_room resident)

| family | opening(s) | where it is valid | receive / interaction it supports | plausible opening animations (start -> end at this opening) |
|---|---|---|---|---|
| in the wheelchair, hands in lap (s01 care_room's own wheelchair opening) | s01 care_room `wheelchair` (benchmark/s01/data/openings.json), and `wc_table`, `wc_coffee` (the same body pose with a table) | anywhere the wheelchair is parked: table, window, door, slider, beside the sofa or the bookshelf, vanity approach | on the lap (`on_person` thighs), cover legs (`covering`), within reach on a surface (`within_reach`) | wheels himself up (self-propelled: hands on the rims, then into the lap); pushed in by the robot or the adult; parked earlier, reading / dozing (head nods) and looks up |
| wheelchair, both hands palm up in the lap | `wc_lap_up` | anywhere | into the lap or the hands (`resting_in_hand`, `on_person`) | winding wool, looking at his hands; turns from the table to face the robot |
| wheelchair, hands on the thighs near the knees, lap free | `wc_thighs` | anywhere | cover legs / lap blanket, lap items | dozes and wakes; rubs his knees; settles after being pushed |
| wheelchair, forearms on both armrests, lap clear | `wc_armrests` | anywhere | blanket over the lap, things on the lap, being pushed | pushed by the robot (handles), arrives at the window / balcony; sits up from leaning |
| wheelchair, right palm up at the armrest front | `wc_armrest_rx`, `wc_coffee_rx` | anywhere | into the right hand (`resting_in_hand`, `held`) | turns his head to the robot and opens his hand; lowers the right hand from waving |
| wheelchair, right palm up held forward at chest height | `wc_forward_rx` | anywhere | into the right hand: a book, a bag handle | reaches forward to take it; points at a shelf, then holds his hand out |
| wheelchair, right hand cupped forward above the lap | `wc_cupped_rx` | anywhere | pills / small things into the cupped palm | looks up from the newspaper and holds out his hand |
| wheelchair, right hand forward above the lap, palm up, fingers and thumb curled round as for a mug | `wc_grip_rx` | anywhere | a glass or mug into the hand (`resting_in_hand`, `held`) | reaches for the jug and cannot, drops the arm, then holds the hand out |
| wheelchair, both arms forward slightly raised, elbows bent | `wc_dress` | anywhere | help him put on a cardigan (arms into the sleeves) | rubs his hands, shivers, holds his arms out |
| wheelchair, head bowed, arms forward and down | `wc_bow` | anywhere | an apron loop over the head, ties behind | wheels himself to the table, then bows his head |
| wheelchair, both hands on the wheel hand rims | `wc_rims` | anywhere | support: the robot pushes him (the hands then go to the lap) | self-propels to the place and stops |
| wheelchair at the dining table, right forearm on the table, palm up | `wc_table_rx` | s02 kitchen_dining P1 (table top 0.76 m, knee clearance 0.693 m), any table of that height | into the hand; within reach on the table | wheels himself to the table (or pushed in), lays his forearm on the table |
| wheelchair at the dining table, both forearms on the table edge | `wc_table_both` | s02 kitchen_dining P1 | a bowl set in front of him, within reach | wheels himself over, rests his forearms on the table |
| seated on the sofa end seat (from his s01 care_room armchair opening) | `sofa` | s03 living_foyer sofa_three_seat seat_0 (seat top 0.43 m) | on the lap, cover, within reach on the sofa arm / side table | transfer from the wheelchair to the sofa (support a transfer), settles back |
| sofa, right forearm on the sofa arm, palm up | `sofa_rx` | s03 living_foyer sofa seat_0 | into the right hand | turns to the robot and opens his hand |
| wheelchair at the vanity, knees under the counter | `wc_vanity` (right hand on the counter edge), `wc_vanity_rx` (palm up on the counter) | s04 care_bathroom W1 (counter 0.84 m) | within reach on the counter; into the hand | wheels himself in to the vanity |
| shower seat, WC, wheelchair with the footplates folded | s04 care_bathroom's own seated openings; arm variants with `resident_in_home.settle_variant` on s04 care_bathroom's records | s04 care_bathroom | as s04 care_bathroom's list | transfer onto the seat (support a transfer) |

### The adult (`mother`)

| family | opening(s) | receive variant | plausible opening animations |
|---|---|---|---|
| standing | `stand` | `stand_rx` (right palm up held forward) | walks in and stops; turns to face the robot |
| standing at the changing table, left hand on the baby | `changing_hand` (with `changing` for the baby) | `changing_rx` (right palm up held forward over the table edge) | undresses / soothes the baby; unfastens the nappy |
| seated in the nursing glider | `glider` | `glider_rx` (right forearm on the armrest, palm up) | sits down into the glider; starts gliding |
| glider with the baby on her lap | `lap` | not achieved (`lap_rx`: the baby slides off without her right hand): use `within_arm_reach` on the armrest | sits down with the baby; rocks |
| kneeling at the crib (hands on the rail) / kneeling sitting back on her heels at the play mat | `kneel_crib`, `kneel_mat` | - | kneels down from standing; rises to her knees from sitting on the mat |
| sitting cross-legged / wide V on the play mat | `mat_sit` | (to do) | plays, shakes a rattle |
| seated on a chair / the bed edge | `sit_chair`, `bed_edge` | (to do) | sits down |
| seated on the sofa, hands on her thighs, lap clear | `sit_sofa_thighs` | (into the lap: `on_person`) | sits down, folds laundry |
| standing holding the baby (shoulder, hip), holding a basket | not available (person-on-person standing holds) | | |

### The child (`child`)

| family | opening(s) | receive variant | plausible opening animations |
|---|---|---|---|
| standing | `stand` | `stand_rx` | walks in, stops; turns to the robot |
| seated on a chair / at the desk | `sit_chair`, `desk` | `sit_chair_rx` | sits down, writes, looks up |
| on the bed edge | `bed_edge` | `bed_edge_rx` | sits up in bed and swings the legs out |
| lying in bed | `bed_lying` | `bed_lying_rx` (right arm out on the mattress, palm up) | turns onto the back, opens the hand |
| on the sofa | `sit_sofa` | (to do) | climbs onto the sofa |
| cross-legged on the rug | not achieved (no passive balance on the sit bones); fallback `kneel_rug` (kneeling back on his heels) | `kneel_rug` with a hand on the knee: to do | kneels at the track, sits back |
| standing, hook hand / arms out and back | `stand_hook_rx`, `stand_arms_back` | bag handle on the fingers; cardigan over the shoulders | walks over, turns, holds out the hand |
| desk, forearms on the desk | `desk_both` | within reach on the desk | sits down, pulls the chair in |
| bed edge, hands cupped in the lap | `bed_edge_cupped` | a cup into both hands (wash-cloth test) | sits up and swings the legs out |

### The baby (`baby`)

`crib`, `changing`, `mat`, `lap` (on the adult), `changing_hand` / `changing_rx` (with the adult), `mat_sitting` (sitting in a U-shaped
nursing pillow on the play mat: s06 nursery must add that pillow, 0.42 x 0.40 m, 0.13 m tall). No receive pose: use `within_arm_reach` (the
adult), `on_person`, `covering`. Held at the adult's shoulder or hip: not built yet.

## 8. Appearance

Four people: the old person (the s01 care_room resident, unchanged), the carer `mother`, the child `child`, the baby `baby`. Everything
here is look only (render meshes and materials); no contact shape, record or simulation number depends on it, except the
republished `glider_shoulder_rx` (below).

- **Look per opening.** `make_member(role, prefix, opening=key)` picks the member's expression and gaze for that opening
  (`household.OPENING_LOOKS`; a carer's `*_rx`: attentive, eyes on the robot; otherwise `DEFAULT_LOOK`). Expressions are Anny's
  ARKit face units (`EXPRESSIONS`: smile, attentive, tender, rest, asleep, content); gaze turns the eyeballs (`GAZE`). Rooms that
  build members themselves must pass `opening=` to get it (s06 nursery: `benchmark/s06/adapter.py`).
- **Hair** (`HEAD_STYLE`, `resident_detail._hair_member`): carer: a low bun, side parting on her left, soft irregular hairline
  (`line_fade`, `line_jitter`, `line_noise`), fine short hairs along the front and temples (`baby`), hair lying close to the scalp at
  varied heights (`lift`, `lift_var`); boy: a dense short cut with a slight sweep; infant: fine, even, wispy hair, faint sparse
  brows (`brow`, `brow_mel`); the hair painted into the baby's skin texture is covered (`scalp_mix`).
- **Skin** (`SKIN_LOOKS`, `resident_detail.bl_skin_material`): less subsurface weight and radius, stronger pores and fine lines,
  more roughness variation, a subtle own lip tint. The s01 care_room resident keeps the defaults.
- **Clothes**: carer: sage smooth cotton jersey top and oatmeal lounge trousers with ease (`tailor.hang`: the top falls straight from
  the bust over waist and navel, spanning the hollow between the breasts, fading out at the armpits; the legs fall from the seat),
  grey fleece slippers; boy: mustard jersey top, grey-navy joggers, navy fleece slippers over soft grey socks made from his own
  feet (`_socks`; the slipper mesh alone showed his instep and toes; it stays, its sole sets the height the openings stand on);
  pyjamas variant kept, barefoot; infant: a one-piece suit printed with small soft-blue stars (`_print_diffuse`, made on
  first use into the user cache unless the pack has it), soft-blue ribbing, the legs' hem evened (`_even_hem`). Joint folds at elbows, knees and
  wrists (`_joint_folds`, scaled with the body). The covered skin near exposed skin stays drawn under a stand-off collar
  (`hide_margin_exposed`; a black patch showed at the carer's nape).
- **glider_shoulder_rx** (s06 nursery): the baby held against her chest by her left arm alone - forearm under its bottom,
  hand spread on its lower back (two grips: `lowerarm01.L` to its root, `wrist.L` to its `spine05`) - leaning 18 deg into her, its
  head at her left shoulder, elbows bent (`GLIDER_SHOULDER_RX`); her right hand rests palm down on her right thigh, loosely curled
  (receive arm ("lap_mid", "down", "relaxed"): not a palm-up receiving hand; a palm turned up there read as a broken arm). She looks
  at the robot. Check: drift 0.60 / 0.69 deg, penetration 0.09 / 0.53 mm, person 0.04 mm, hand clip 0 mm; kept: infant head drop
  32 mm, pelvis shift 111 mm (limit 130).

## 9. Comfortable joint ranges

`roboaide/resident/comfort.py` gives each joint axis the range a resting member may use - well inside the anatomical limits of
`data/joints.yaml`: forearm rotation +-72 (a hand held out palm up turns about 70; the 87 stop read as broken), wrist flexion +-50
and deviation -15..25, elbow -1..145 (a child's and an infant's -5: their elbows normally extend past straight; the baby rests with
its elbows fully bent, to 148.5), shoulder rotation -55..70, knee -3..150 and rotation +-25.5, ankle, hip; every other axis 90 % of
its range. Members are clamped into these ranges while posing (`household_poses._clamp_rom`, 4 deg in
from the ends on the named axes) and `handover.orient_palm` turns a member's forearm and wrist only within them (a "palm up" hand is
as far up as is comfortable, not supinated to the stop). `make` publishes a record only inside them, and
`tests/unit/resident/test_household_comfort.py` checks every published record.
