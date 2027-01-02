"""Water filter jug: the reservoir drains through the seated cartridge into the jug; a new cartridge's first fills carry carbon fines
and must be discarded; the cartridge's life is counted in litres and shown on the lid indicator.

The jug body holds two LiquidContainers (the reservoir above, the jug below, opening at the spout), the cartridges are free bodies held
in the reservoir socket by PressFitPlug welds, the lid is a hinge. This behaviour moves water from the reservoir to the jug at the rate
the cartridge allows (or fast and unfiltered with no cartridge) and keeps each cartridge's record.
"""

from robocare.behaviors.core import Behavior, In, Obs, Out, register
from robocare.behaviors.devices import LiquidContainer
from robocare.behaviors.library.lidded_vessels import SpoutVessel


@register
class FilterReservoir(LiquidContainer):
    """Respect the upper lid even before the first 10 ms liquid update."""

    def setup(self, info):
        super().setup(info)
        liquid = self.f["liquid"]
        liquid.set_closed(self.name, self._closed(dict(lid=info["lid"]["pos"])))


@register
class FilteredWater(SpoutVessel):
    """The lower chamber has no open rim. Only the cartridge socket feeds it; a side spout discharges it."""

    contract = (
        "opening is the centre of the lower chamber's ceiling; spout is its outlet. The upper vessel owns the lid."
    )
    outputs = LiquidContainer.outputs
    observables = LiquidContainer.observables

    def setup(self, info):
        super().setup(info)
        liquid = self.f["liquid"]
        liquid.set_closed(self.name, True)
        self.s["_jet"] = None

    def _closed(self, inp):
        return True  # No direct stream inlet or rim overflow. SpoutPour is independent of the rim.

    def _jet(self, jet):
        self.s["_jet"] = jet
        jets = self.f["liquid"].__dict__.setdefault("jets", {})
        if jet is None:
            jets.pop(self.name, None)
        else:
            jets[self.name] = jet

    def restore_state(self, st):
        super().restore_state(st)
        self._jet(self.s["_jet"])

    def step(self, inp, dt):
        before = self.s["spout_out_l"]
        out = super().step(inp, dt)
        # No decorative stream mesh on this asset. Publish only the actual metered jet.
        if out.pop("stream"):
            self._mix()
            self.s["too_hot"] = self.s["volume_l"] > 1e-4 and self.s["temp_c"] > self.p["hot_c"]
            self._jet(
                dict(
                    top=inp["spout"][0].tolist(),
                    into=self.s["spout_into"],
                    rate_lps=(self.s["spout_out_l"] - before) / dt,
                    radius=self.p["spout_bore"],
                )
            )
        elif self.s["_jet"] is not None:
            self._jet(None)
        return out


@register
class FilterJug(Behavior):
    fields = ("liquid",)
    contract = (
        "Two LiquidContainer behaviours, the reservoir and the jug (names in the parameters); one PressFitPlug per cartridge body "
        "(its `attached` bound here, in the order of the parameter cartridges)."
    )
    inputs = dict(seated=In("observable", "each cartridge's PressFitPlug `attached`", many=True), t=In("time"))
    outputs = dict(
        indicator=Out("emission", "lid indicator: green / amber / red for the seated cartridge", required=False)
    )
    name_params = ("reservoir", "jug", "cartridges")
    params = dict(
        reservoir=("fj_res", "", "reservoir LiquidContainer"),
        jug=("fj_jug", "", "jug LiquidContainer"),
        cartridges=(["cartridge"], "", "cartridge body names, one per bound seated input"),
        used_l=({}, "L", "litres already filtered by each cartridge at the start {name: L}"),
        primed=({}, "", "fills already discarded by each cartridge at the start {name: n}"),
        q_filter=(0.0065, "L/s", "flow through a seated cartridge (about 1 L in 2.5 min)"),
        q_bypass=(0.05, "L/s", "flow through the empty socket (unfiltered)"),
        life_l=(150.0, "L", "cartridge life"),
        amber_frac=(0.15, "", "amber when less than this share of the life is left"),
        rinse_fills=(2, "", "fills of a new cartridge to discard"),
        fill_l=(0.6, "L", "a reservoir passing this much counts as one fill"),
    )
    observables = dict(
        cartridge=Obs("str", "", "seated cartridge body, '' when the socket is empty"),
        filtering=Obs("bool", "", "water is passing the cartridge now"),
        indicator=Obs("str", "", "green / amber / red / off (no cartridge)"),
        left_frac=Obs("float", "", "life left of the seated cartridge"),
        used_l=Obs("dict", "L", "{cartridge: litres filtered}"),
        fills=Obs("dict", "", "{cartridge: completed fills}"),
        unfiltered_l=Obs("float", "L", "water that passed with no cartridge seated"),
        rinse_l=Obs("float", "L", "carbon-fines rinse water produced (must be discarded)"),
    )

    watch = ("seated",)

    def _active(self):
        # Read the reservoir itself, not a lagged volume observable.
        # A final dry tick clears filtering after the last drop.
        return self.s["filtering"] or self.f["liquid"].volume(self.p["reservoir"]) > 0.0

    def setup(self, info):
        p = self.p
        self.s.update(
            cartridge="",
            filtering=False,
            indicator="off",
            left_frac=0.0,
            unfiltered_l=0.0,
            rinse_l=0.0,
            used_l={c: float(p["used_l"].get(c, p["used_l"].get(c.rsplit("/", 1)[-1], 0.0))) for c in p["cartridges"]},
            fills={c: int(p["primed"].get(c, p["primed"].get(c.rsplit("/", 1)[-1], 0))) for c in p["cartridges"]},
            _pass=0.0,
        )

    def step(self, inp, dt):
        s, p, lq = self.s, self.p, self.f["liquid"]
        seated = [c for c, on in zip(p["cartridges"], inp["seated"]) if on]
        cart = seated[0] if seated else ""
        if cart != s["cartridge"]:
            s["_pass"] = 0.0
        s["cartridge"] = cart
        res, jug = p["reservoir"], p["jug"]
        v_res = lq.volume(res)
        room = max(0.0, lq.static[jug]["cap"] - lq.volume(jug))
        q = p["q_filter"] if cart else p["q_bypass"]
        dv = min(v_res, q * dt, room)
        s["filtering"] = bool(cart) and dv > 0
        if dv > 1e-9:
            T = lq.temp(res)
            mix, attrs = lq.contents(res)
            lq.remove(res, dv)
            water = sum(mix.get(k, 0.0) for k in ("water", "filtered_water"))
            passed = dv * water / v_res
            if not cart:
                s["unfiltered_l"] += passed
            elif passed:
                rinse = s["fills"][cart] < p["rinse_fills"]
                kind = "rinse_water" if rinse else "filtered_water"
                mix.pop("water", None)
                mix.pop("filtered_water", None)
                mix[kind] = mix.get(kind, 0.0) + water
                if rinse:
                    s["rinse_l"] += passed
                s["used_l"] = dict(s["used_l"], **{cart: s["used_l"][cart] + passed})
                s["_pass"] += passed
            lq.add(jug, dv, T, mix=mix, attrs=attrs)
        if cart and v_res - dv < 1e-6 and s["_pass"] >= p["fill_l"]:  # reservoir ran empty after a fill: one fill done
            s["fills"] = dict(s["fills"], **{cart: s["fills"][cart] + 1})
            s["_pass"] = 0.0
        if cart:
            left = max(0.0, 1.0 - s["used_l"][cart] / p["life_l"])
            s["left_frac"] = left
            s["indicator"] = "red" if left <= 0.0 else "amber" if left < p["amber_frac"] else "green"
        else:
            s["left_frac"], s["indicator"] = 0.0, "off"
        col = {"green": [1.0, 0.2, 1.0, 0.35], "amber": [1.0, 1.0, 0.65, 0.1], "red": [1.0, 1.0, 0.15, 0.1]}.get(
            s["indicator"]
        )
        return dict(indicator=col or 0.0)


def chambers(name, rows, frames):
    """The spout is an outlet. The 135 mm chamber starts 3 mm above the base."""
    for row in rows:
        if row["type"] != "LiquidContainer":
            continue
        if row["name"] == name + "_res":
            row["type"] = "FilterReservoir"
        elif row["name"] == name + "_water":
            frames[name + "_chamber"] = dict(body=name + "_jug", pos=[0.0, 0.0, 0.138])
            row.update(type="FilteredWater", bind=dict(opening=name + "_chamber", spout=name + "_spout"))
            row["params"]["spout_q_max"] = row["params"]["q_max"]


def bindings(j, carts, used_l=None, primed=None):
    """Filter jug instance j (s02_filter_jug: bodies j_jug, j_lid) with its cartridge instances (s02_filter_cartridge, body c_body), each
    seated by a press-fit weld named c_weld (room step "weld" / the bench's equality). Values as the bench (bench_filter_jug)."""
    B = []  # the jug's own rows (reservoir, jug, lid hold) are in filter_jug's object.json
    for c in carts:
        B.append(
            dict(
                name=f"{c}_fit",
                type="PressFitPlug",
                bind=dict(force=f"{c}_weld", lid=f"{c}_top", seat=f"{j}_socket", weld=f"{c}_weld", capture=f"{c}_weld"),
                params=dict(release_force=8.0, tol=0.006),
            )
        )
    B.append(
        dict(
            name=j,
            type="FilterJug",
            bind=dict(seated=[f"{c}_fit.attached" for c in carts], indicator=f"{j}_indicator"),
            params=dict(
                reservoir=f"{j}_res",
                jug=f"{j}_water",
                cartridges=[f"{c}_body" for c in carts],
                used_l=used_l or {},
                primed=primed or {},
                fill_l=0.5,
            ),
        )
    )
    return B
