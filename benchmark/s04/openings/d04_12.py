from .grooming import LOTION
from .storage import BALM, PACK, lay


def prepare(b, setup):
    lay(b, {PACK: (2.8, .376, .84), LOTION: (2.954, .374, .84), BALM: (3.068, .245, .84)})
