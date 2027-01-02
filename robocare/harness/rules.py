"""Robot tool limits, timing, opening parameters and resident profiles."""

import math

MAX_CODE_WALL_S = 600.0

CONSTANTS = {
    "think_latency_s": (0.0, "s", "Extra artificial delay before an action for control experiments."),
    "tool_timeout_s": (
        120.0,
        "s",
        "The most simulated seconds one tool call may run (when the tool sets no limit of its own)",
    ),
    "run_code_sim_s": (0.0, "s", "Additional fixed simulation time for code tool experiments."),
    "run_code_wall_s": (120.0, "s", "Wall-time limit of one run_code"),
    "checkpoint_every_s": (
        300.0,
        "s",
        "Wall time between rolling recovery snapshots. Zero saves after every action with physics progress.",
    ),
    "settle_s": (
        0.4,
        "s",
        "Seconds of physics settling after the initial state is set up and the random perturbations are applied",
    ),
    "max_protocol_errors": (20, "count", "Number of invalid messages from the agent after which the episode is ended"),
    "g2_speed_window_s": (0.1, "s", "Interval over which tool replies measure link displacement."),
    "wait_long_max_s": (
        600.0,
        "s",
        "The most simulated seconds one wait may last (tasks with waiting, such as cooking rice or boiling water, may wait long in one call; the harness runs the simulation through in one go)",
    ),
    "jitter_xy_m": (0.01, "m", "Amplitude of the planar position perturbation of unrelated objects"),
    "jitter_yaw_deg": (8.0, "°", "Amplitude of the heading perturbation of unrelated objects"),
    "jitter_max_mass_kg": (3.0, "kg", "Objects heavier than this (furniture) are not perturbed"),
}


def validate_override(name, value):
    if name not in CONSTANTS:
        raise ValueError("unknown constant")
    if name == "max_protocol_errors":
        if type(value) is not int or value < 1:
            raise ValueError("expected a positive integer")
        return
    if type(value) not in (float, int) or not 0 <= value < math.inf:
        raise ValueError("expected a finite nonnegative number")
    if name == "run_code_wall_s" and not 0.001 <= value <= MAX_CODE_WALL_S:
        raise ValueError(f"expected 0.001 to {MAX_CODE_WALL_S:g} s")
    if not value and name in {"tool_timeout_s", "run_code_wall_s", "g2_speed_window_s", "wait_long_max_s"}:
        raise ValueError("expected a positive duration")


# A passive resident's persona supplies the role description and usable hands.
# A task may add one supported modifier.
# In a task: role card persona: P1, modifier: hemiplegia (optional); in randomization persona_variants write "P1" or "P1+hemiplegia".
PERSONAS = {
    "P1": dict(label="bedridden", resident="bedridden", hands=("L", "R")),
    "P2": dict(label="wheelchair user", resident="wheelchair", hands=("L", "R")),
    "P3": dict(label="walker user", resident="walker", hands=("L", "R")),
    "P4": dict(label="relatively healthy", resident="healthier", hands=("L", "R")),
    "child": dict(label="first grader", resident="child", hands=("L", "R"), modifiers=()),
    "mother": dict(label="mother", resident="mother", hands=("L", "R"), modifiers=()),
    "infant": dict(label="infant", resident="infant", hands=(), modifiers=()),
}
# Modifiers: what they change on a base class. Hemiplegia defaults to a weak left side (uses only the right hand)
MODIFIERS = {
    "memory": dict(label="poor memory"),
    "hearing": dict(label="hard of hearing"),
    "vision": dict(label="poor eyesight"),
    "hemiplegia": dict(label="hemiplegia (left side weak, uses only the right hand)", hands=("R",)),
}
# the English names (bedridden / wheelchair / walker / healthier) mean P1-P4 too; a persona named by its own English name needs no alias
PERSONA_ALIASES = {p["resident"]: k for k, p in PERSONAS.items() if p["resident"] != k}
# every persona a task file may name (a base class, or a base class + one modifier it supports)
PERSONA_SPECS = [
    p + ("+" + mod if mod else "")
    for p in (*PERSONAS, *PERSONA_ALIASES)
    for mod in (None, *PERSONAS[PERSONA_ALIASES.get(p, p)].get("modifiers", MODIFIERS))
]


def canon_persona(spec):
    """Normalizes a persona spec to "P1" / "P1+hearing" (English names become numbers); unknown specs are returned as they are and persona() reports them."""
    base, _, mod = str(spec).partition("+")
    base = PERSONA_ALIASES.get(base, base)
    return base + (f"+{mod}" if mod else "")


def persona_spec(role, realized=None):
    """The persona spec of this episode: "P1" or "P1+hearing". The one drawn by randomization wins, otherwise the role card's persona plus its modifier."""
    if realized and realized.get("persona"):
        return canon_persona(realized["persona"])
    return canon_persona(role["persona"] + (f"+{role['modifier']}" if role.get("modifier") else ""))


def persona(spec):
    """Persona spec -> the persona dict the harness uses: the base class's fields, the ones the modifier changes, id / base / modifier / label / resident (English name)."""
    spec = canon_persona(spec)
    base, _, mod = spec.partition("+")
    if base not in PERSONAS or (mod and mod not in PERSONAS[base].get("modifiers", MODIFIERS)):
        raise KeyError(
            f"no such persona: {spec} (base classes {list(PERSONAS)}, modifiers {list(MODIFIERS)}; write P1 or P1+hearing)"
        )
    d = dict(PERSONAS[base], id=spec, base=base, modifier=mod or None)
    d.pop("modifiers", None)
    if mod:
        m = MODIFIERS[mod]
        d.update({k: v for k, v in m.items() if k != "label"})
        d["label"] = f"{PERSONAS[base]['label']}, {m['label']}"
        d["resident"] = f"{PERSONAS[base]['resident']}+{mod}"
    return d


# Kinds of job the robot files for the staff (the todo of the report tool)
TODO_KINDS = ("restock", "repair", "cleaning", "message", "other")


TASK_CLASSES = ("general", "care")
ROLE_TAGS = ("obstacle", "handover", "information", "chore", "cooperation", "verification", "control")


class Constants:
    """The constant table of one task: the global table + the task's own additions. get("name") or resolve("const:name")."""

    def __init__(self, extra=None):
        self.table = {k: dict(value=v, unit=u, why=w, source="rules.py") for k, (v, u, w) in CONSTANTS.items()}
        for k, d in (extra or {}).items():
            self.table[k] = dict(value=d["value"], unit=d.get("unit", ""), why=d["why"], source="task")
        self.used = set()

    def get(self, name):
        if name not in self.table:
            from .agent.schema import suggest

            raise KeyError(f"no constant {name!r}{suggest(name, self.table)}")
        self.used.add(name)
        return self.table[name]["value"]

    def resolve(self, v):
        """ "const:name" becomes its value; anything else is returned as it is."""
        if isinstance(v, str) and v.startswith("const:"):
            return self.get(v[6:])
        return v
