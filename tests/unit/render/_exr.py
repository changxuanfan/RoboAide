"""Minimal OpenEXR reader for render tests (no OpenEXR module in the venv): scanline, single- or multi-part (Blender 5 multilayer),
NONE / ZIPS / ZIP compression, half or float channels. read_exr(path) -> {channel name: float32 array (H, W)}."""
import struct
import zlib

import numpy as np


def _hdr(b, i):
    hdr = {}
    while b[i] != 0:
        j = b.index(b"\0", i); name = b[i:j].decode(); i = j + 1
        j = b.index(b"\0", i); typ = b[i:j].decode(); i = j + 1
        n = struct.unpack_from("<i", b, i)[0]; i += 4; hdr[name] = (typ, b[i:i + n]); i += n
    return hdr, i + 1
def _part(hdr):
    ch, raw = [], hdr["channels"][1]; k = 0
    while raw[k] != 0:
        j = raw.index(b"\0", k); nm = raw[k:j].decode(); k = j + 1
        pt = struct.unpack_from("<i", raw, k)[0]; k += 16; ch.append((nm, pt))
    comp = hdr["compression"][1][0]
    x0, y0, x1, y1 = struct.unpack("<4i", hdr["dataWindow"][1])
    lpc = {0: 1, 2: 1, 3: 16}[comp]; H = y1 - y0 + 1
    nch = struct.unpack("<i", hdr["chunkCount"][1])[0] if "chunkCount" in hdr else (H + lpc - 1) // lpc
    return dict(ch=ch, comp=comp, x0=x0, y0=y0, x1=x1, y1=y1, W=x1 - x0 + 1, H=H, lpc=lpc, nch=nch)
def read_exr(p):
    """Single-part or multi-part (Blender 5 multilayer) scanline EXR; NONE / ZIPS / ZIP; all parts' channels in one dict."""
    b = open(p, "rb").read(); multi = bool(struct.unpack_from("<I", b, 4)[0] & 0x1000); i = 8; parts = []
    while True:
        hdr, i = _hdr(b, i); parts.append(_part(hdr))
        if not multi or b[i] == 0:
            break
    if multi:
        i += 1
    tables = []
    for P in parts:
        tables.append(struct.unpack_from(f"<{P['nch']}Q", b, i)); i += 8 * P["nch"]
    size = {0: 4, 1: 2, 2: 4}
    out = {}
    for pi, (P, offs) in enumerate(zip(parts, tables)):
        W, ch = P["W"], P["ch"]
        for nm, _ in ch: out[nm] = np.zeros((P["H"], W), np.float32)
        for o in offs:
            if multi: o += 4
            y, n = struct.unpack_from("<ii", b, o); data = b[o + 8:o + 8 + n]
            nl = min(P["lpc"], P["y1"] - y + 1)
            exp = nl * W * sum(size[pt] for _, pt in ch)
            if P["comp"] != 0 and n < exp:
                t = np.frombuffer(zlib.decompress(data), np.uint8).astype(np.int64)
                t[1:] -= 128
                t = (np.cumsum(t) % 256).astype(np.uint8)
                h = (len(t) + 1) // 2
                r = np.empty_like(t); r[0::2] = t[:h]; r[1::2] = t[h:]; data = r.tobytes()
            k = 0
            for li in range(nl):
                for nm, pt in ch:
                    dt = {1: "<f2", 2: "<f4", 0: "<u4"}[pt]
                    out[nm][y - P["y0"] + li] = np.frombuffer(data, dt, W, k).astype(np.float32); k += W * size[pt]
    return out
