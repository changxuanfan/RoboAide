"""The nursery requester and the people sharing her opening."""

CHANGING = {1, 15}
CRIB = {4, 9, 14}
STANDING = {2, 5, 7, 12}
SEATED_HANDOVER = {6, 8, 9, 11, 13}


def cast(key, scene_state, setup, persona):
    if key is None:
        if persona and persona.get("id") == "mother":
            raise ValueError("Missing nursery service binding")
        return None
    if key not in {f"S06-{n:02d}" for n in range(1, 16)} or not persona or persona.get("id") != "mother":
        raise ValueError("Invalid nursery beneficiary")
    n = int(key[-2:])
    start = (
        "changing_rx"
        if n in CHANGING
        else "standing"
        if n in STANDING
        else "glider_rx"
        if n in SEATED_HANDOVER
        else "glider"
    )
    if (scene_state, setup) != ("nursery_" + start,) * 2:
        raise ValueError("Wrong opening for requested service")
    return {"mother", "baby"} if n in CRIB | CHANGING else {"mother"}
