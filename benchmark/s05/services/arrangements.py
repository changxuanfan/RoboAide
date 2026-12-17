"""Released placements, visible relationships and independent mechanisms."""

from benchmark.services.measure import joint, upright

from .openings import ITEMS


def evaluate(self, b, k):
    o = b.obs
    xyz = lambda n: b.data.xipos[b.model.body(n).id]
    ok = True
    bad = False

    def place(n, t):
        x, y, z = xyz(n)
        if t in "abcde" and len(t) == 1:
            return 0.46 < y < 0.95 and 1.25 < x < 2.81 and self.released(b, n, "rug_rug")
        if t in ("p", "q", "r"):
            return (
                1.66 < y < 2.09 and (3.39 < x < 3.8 if t == "q" else 3.0 < x < 3.39) and self.released(b, n, "quilt")
            )
        if t == "toy":
            return self.released(b, n, "toy_basket_hamper") and 2.34 < x < 2.78 and 2.23 < y < 2.57
        if t == "anchor":
            dx, dy = (xyz(n) - xyz("rug_xylophone_r3_body"))[:2]
            return self.released(b, n, "rug_rug") and abs(dx) <= 0.26 and -0.47 <= dy < -0.145
        if t in ("left", "middle", "right", "table", "sofa"):
            return 0.4 < x < 1.05 and 2.28 < y < 3.20 and self.released(b, n, "world")
        return self.released(b, n, {"chair": "chair_seat", "stool": "craft_stool_stool", "drawer": "bedside_drawer"}[t])

    locations = {}
    for n, t in ITEMS[k]:
        locations[t] = xyz(n)
        ok &= place(n, t)
    if k == 10:
        ok &= all(locations[p][0] + 0.05 < locations[q][0] for p, q in zip("ab", "bc"))
        ok &= max(locations[p][1] for p in "abc") - min(locations[p][1] for p in "abc") < 0.2
        ok &= all(0.24 <= o(f"curtains_curtain_{a}.open_frac") <= 0.40 for a in "ab")
        ok &= upright(b, "p3_lantern_body") > 0.92
    if k == 14:
        ok &= 0.22 < joint(b, "dollhouse_front_l_hinge") < 0.85 and joint(b, "dollhouse_front_r_hinge") > 1.1
        l, mid, r, t, s = (locations[n] for n in ("left", "middle", "right", "table", "sofa"))
        ok &= (
            l[0] < mid[0] < r[0]
            and max(l[1], mid[1], r[1]) - min(l[1], mid[1], r[1]) < 0.12
            and t[1] < r[1] - 0.09
            and s[1] < l[1] - 0.09
            and abs(t[0] - r[0]) < 0.15
            and abs(s[0] - l[0]) < 0.15
        )
    if k == 15:
        ok &= not o("aquarium_light.lit")
        bad |= not o("aquarium_lid.closed") or o("feeder.strokes") > 0
    if k == 18:
        x, y, _ = xyz("seat_poems_book_spine")
        ok &= 1.66 < y < 2.09 and locations["r"][0] < x < locations["q"][0]
        ok &= o("book_stand.front_open") and o("book_stand.page") == 1 and not o("lamp_bedside.lit")
        ok &= joint(b, "seat_poems_book_front") > 2.6 and self.released(b, "seat_poems_book_spine", "quilt")
        bad |= not o("bed_wall_lamp_bulb.lit") or not o("night_light.lit")
    return bool(ok), bool(bad)
