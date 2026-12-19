from benchmark.home.openings import configure

from .visits import COFFEE_TRAY, LID, LOADED, LOUNGE, MAT, POT, TCUPS, TIN_LID, TROLLEY


def prepare(b, setup):
    # The opposite mat is the receiving area. Do not stage the old book or
    # magnifier task there, or ask the resident to clear it for the tray.
    configure(b, setup, {'keep': [MAT, TROLLEY, *LOADED, TIN_LID, *TCUPS, POT, LID, COFFEE_TRAY, LOUNGE]})
