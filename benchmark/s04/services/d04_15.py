from .storage import CLEAN, PACK, USED, lay


def prepare(b, setup):
    lay(b, {PACK: (3.348, 1.13, 1.05), CLEAN: (3.026, .367, .84), USED: (.225, 1.72, .451)})
