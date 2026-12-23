"""Select the baked face for a resident, then animate eyes and head attachments."""
import hashlib
import json

import numpy as np

# data89 was indexed with unrounded Anny skin coordinates. Each pair
# identifies one complete published head, including its style and topology.
# Keys use the near-zero convention below. Values are the original IDs
# verified against the data89 visual rig index, so older packs still work.
_DATA89_HEADS = {
    "258669d463f660b929d2292449e2a705ad5814875edb7e3d18e3afbb0b443555":
        "3ab592e3b5f20c4cb38718764bfd86d3f219724eb57b969b747bd82ae06d21b1",
    "2ae39875f54a7445d8b75f5d8a74b7dc05bd0fe62392083807ca625546bc6edb":
        "e1d61e85f22210beb1937bebd03d82eaaa5cb5dc29f72f1fe5e825cb4e8e9d84",
    "38b6e67a8825fbcb840a0df530001692a828057de0abfb81480d30bde07a9d4a":
        "0fc6355bd9ad0e73705a8925d43e4661db6cadbaaee2c18020090e7a48d80885",
    "468bf3cb2d479169d9c2bd0173c2213c71d3e5b755f30fd46199ddfaa83e888e":
        "23bcd3a9381130dbcf4e5f88270041e38035207c54a3dde579327807c483ab29",
    "5ce95617d36771c41d217340e1930b1870f445db0283629a25b758d2f80c431f":
        "d5be8a3d0a571a9bf492a7fcee9662d627ae9606c8f23d3294ec68206d3d07f7",
    "5f4ea1dc17265fd89de6bc1be6de0eaf1ffd5fa677d38d0f879c3fb16300c8a6":
        "15f69e3ba8604fd412ec293723dd8d8028a32cb5fccb6143fa71d23928454f9d",
    "7983fb637fa70a452ec4b68a4be61dd98e9f6d2ba485f8cd8d819c2f939cc649":
        "c5c088a1fece8945c89c5c84ab71598c56fb99d9bec2453e3992e13494cad9ae",
    "de01bf774975c1fe0f0db3a5583c4df97d054c25f7531532cf382d0f8b7c16f2":
        "ec0e050158b31352949c506c05aec132e668f6319508ad3d0138ee29ba072be8",
    "e64709e2ab2cb78f1f9626d05c51b4ca0caec9706f50e83e39bd59fce4a61bbc":
        "2a3f2288fc75f982f01624713c95751364e8d963375caecf855534ac63fc9512",
    "ff2720964fb81cb6165409308d05d389c3b869f915b6d0468cef48562ab65e61":
        "dd8751ab280c0bde7bc6f98ce66bfa426e93a00f6ae36e655bffc10f38b985ca",
}


def head_signature(human):
    """Keep the original identity unless a known data89 head differs only at zero."""
    exact = _head_digest(human)
    if exact in _DATA89_HEADS.values():
        return exact
    return _DATA89_HEADS.get(_head_digest(human, normalize_skin=True), exact)


def _head_digest(human, *, normalize_skin=False):
    style = getattr(human, "head_style", None)
    digest = hashlib.sha256(json.dumps(style, sort_keys=True, allow_nan=False).encode())
    for part in sorted(human.parts, key=lambda p: p["name"]):
        name = part["name"]
        if name in ("skin", "eyes", "eyebrow001", "eyelashes01") or "glasses" in name:
            digest.update(name.encode())
            for key, dtype in (("V", "<f4"), ("F", "<i4")):
                points = np.ascontiguousarray(part[key], dtype=dtype)
                if normalize_skin and name == "skin" and key == "V":
                    # Anny can leave signed zeros or SVD residue on the
                    # symmetry plane. Only normalize a copy for matching.
                    points = points.copy()
                    points[np.abs(points) < 1e-14] = 0.0
                digest.update(str(points.shape).encode())
                digest.update(points)
    return digest.hexdigest()


def with_eyes(backend, state=None):
    """Add the resident's closed-eye state to the visual state of a render request: "eyes:<prefix>skin" = 1 (closed, asleep at
    the start) or 0 (open). Taken from the scene's resident adapter (human and eyes_closed of ResidentPort in
    benchmark/s01/adapter.py). Returned unchanged when there is no resident."""
    el = getattr(backend, "resident", None)
    h = getattr(el, "human", None)
    if h is None:
        return state
    st = dict(state or {})
    st[f"eyes:{h.prefix}skin"] = 1.0 if getattr(el, "eyes_closed", False) else 0.0
    return st


def kabsch(A, B):
    """Find R, t with R @ A + t ≈ B (A, B are (n,3))."""
    ca, cb = A.mean(0), B.mean(0)
    Hm = (A - ca).T @ (B - cb)
    U, S, Vt = np.linalg.svd(Hm)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1, 1, d])
    R = Vt.T @ D @ U.T
    return R, cb - R @ ca
