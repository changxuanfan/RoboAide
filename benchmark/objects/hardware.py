"""Bathroom latch, paper dispenser and electric towel rail."""

from robocare.behaviors.core import Behavior, In, Obs, Out, register
from robocare.behaviors.devices import Inventory, Latch


@register
class S04BathroomDoor(Latch):
    """Read a real cam and bolt. Do not add a second, virtual door constraint."""

    inputs = dict(Latch.inputs, lever=In("joint_pos", "lever angle"), bolt=In("joint_pos", "bolt travel"))
    contract = "Hinged door with the strike at its lower stop and an extending mechanical latch."

    watch = tuple(inputs)

    def _read(self, door, lever, bolt):
        # This is a seating estimate, not the separate privacy lock. A projected
        # bolt outside the keeper (door ajar) must not signal engagement.
        self.s["handle_down"] = abs(lever) > self.p["release_angle"]
        self.s["latched"] = abs(door - self.closed) < self.p["play"] and bolt < self.release

    def setup(self, info):
        super().setup(info)
        self.release = 0.5 * info["bolt"]["range"][1]
        self._read(*(info[k]["pos"] for k in ("door", "lever", "bolt")))

    def step(self, inp, dt):
        super().step(inp, dt)
        self._read(inp["door"], inp["lever"], inp["bolt"])


@register
class S04PaperTowel(Inventory):
    """Count one sheet per full pull. The slide represents the exposed tab.

    This stock abstraction creates no free sheet. The slider is friction-held,
    so it needs a physical return stroke before the next pull can be counted.
    Manual inventory access is through the refill cover.
    """

    inputs = dict(Inventory.inputs, sheet=In("joint_pos", "presented sheet slide"))
    observables = dict(Inventory.observables, pulled=Obs("int", "sheets", "successful strokes at the slot"))
    contract = "Single box with one refill cover and one downward feed stroke."

    watch = (*Inventory.watch, "sheet")

    def setup(self, info):
        super().setup(info)
        self.low, self.high = info["sheet"]["range"]
        self.s.update(pulled=0, _armed=self._stroke(info["sheet"]["pos"]) <= 0.1)

    def _stroke(self, pos):
        return (pos - self.low) / (self.high - self.low)

    def step(self, inp, dt):
        super().step(inp, dt)
        stroke = self._stroke(inp["sheet"])
        if stroke <= 0.1:
            self.s["_armed"] = True
        if self.s["_armed"] and stroke >= 0.9:
            self.s["_armed"] = False
            stock = self.s["counts"]["box"]
            if stock.get("paper towel", 0) > 0:
                stock["paper towel"] -= 1
                self.s["total"] -= 1
                self.s["pulled"] += 1
                self.s["log"].append([inp["t"], "slot", "take", "box", "paper towel", 1, True, ""])


@register
class S04RailDamper(Behavior):
    """Viscous resistance for bathroom rockers and the quarter-turn pump lock."""

    inputs = dict(joint=In("joint_pos", "rocker angle"), on=In("observable", "switch state"))
    outputs = dict(damping=Out("joint_damping", "angular damping"))
    params = dict(torque=(0.040, "N·m", "rocker snap torque"), on_side=("lo", "", "selected end when on"))
    contract = "Bistable rocker with soft stops and a known on side."

    watch = ("joint", "on")

    def _active(self):
        # Another spring can reset this joint even at the same position.
        slot = getattr(self._writers.get("damping"), "_damping_slot", None)
        if slot is None:
            return True
        previous, writer, array, i = slot
        return previous.get(writer) != array.item(i)

    def setup(self, info):
        self.low, self.high = info["joint"]["range"]
        # Match the rail's 60 ms snap. Scale resistance with the spring torque
        # so the smaller light switches still move at their intended loads.
        self.base = self.p["torque"] * 0.060 / (self.high - self.low)
        self.stop = 0.035 * (self.p["torque"] / 0.040)
        self.zone = 0.25 * (self.high - self.low)
        return dict(damping=self.base)

    def step(self, inp, dt):
        # The spring writer resets damping on reversal. Reapply it every step
        # and ease into the selected stop.
        toward_low = inp["on"] == (self.p["on_side"] == "lo")
        remaining = inp["joint"] - self.low if toward_low else self.high - inp["joint"]
        compression = max(0.0, min(1.0, 1.0 - remaining / self.zone))
        return dict(damping=self.base + (self.stop - self.base) * compression**2)


@register
class S04RailHeat(Behavior):
    """One dry rail at a uniform temperature, initially at the building temperature.

    The existing fixed indoor boundary absorbs losses so this approximation cannot
    warm other devices or liquids in the room. No thermostat or textile model.
    """

    every_s = 0.01
    fields = ("heat",)
    inputs = dict(switch=In("observable", "physical heating rocker's on state"))
    params = dict(
        watts=(120.0, "W", "rated resistive power"),
        capacity=(3250.0, "J/K", "rail heat capacity"),
        loss=(3.88, "W/K", "heat transfer to the indoor boundary"),
        initial_on=(False, "", "opening's rocker setting"),
    )
    observables = dict(output_w=Obs("float", "W", "power delivered to the metal"))
    contract = "Electric towel rail with a bistable rocker and a fixed indoor thermal boundary."

    def setup(self, info):
        heat = self.f["heat"]
        heat.add_node(self.name, heat.temp("building"), self.p["capacity"])
        heat.link(self.name, "building", self.p["loss"])
        self._power(self.p["initial_on"])

    def _power(self, on):
        self.s["output_w"] = self.p["watts"] if on else 0.0
        self.f["heat"].set_power(self.name, self.s["output_w"])

    def step(self, inp, dt):
        self._power(inp["switch"])
