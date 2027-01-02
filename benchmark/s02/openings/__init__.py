"""Kitchen and dining room openings."""

from robocare.harness.service import OpeningSpec

HAND = ".tableware.begin_capture"
OPENINGS = {
    "S02-01": OpeningSpec(".kitchen.rice"),
    "S02-02": OpeningSpec(".kitchen.jam"),
    "S02-03": OpeningSpec(".kitchen.garlic", begin_capture=HAND),
    "S02-04": OpeningSpec(".kitchen.scale"),
    "S02-05": OpeningSpec(".kitchen.spoon", begin_capture=HAND),
    # The kitchen starts with the old cartridge fitted and the spare upright.
    "S02-06": OpeningSpec(),
    "S02-07": OpeningSpec(".kitchen.tea"),
    "S02-08": OpeningSpec(".kitchen.cart"),
    "S02-09": OpeningSpec(".kitchen.pills", begin_capture=HAND),
    "S02-10": OpeningSpec(".kitchen.freezer"),
    "S02-11": OpeningSpec(".kitchen.egg"),
    "S02-12": OpeningSpec(".kitchen.aisle"),
    "S02-13": OpeningSpec(".kitchen.armrest", begin_capture=HAND),
    "S02-14": OpeningSpec(".kitchen.dishes"),
    "S02-15": OpeningSpec(".kitchen.cane"),
}
