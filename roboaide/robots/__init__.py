"""The four robots: Stretch 3, TIAGo++, RB-Y1 and G1 (Dex3 hands, GR00T walking controller), one package each (stretch3/, tiago_dual/,
rby1a/, g1/) with build(), a Driver and the maker's native interface. interface.py is the one entry for the four (state() format, emergency
stop, 50 ms averages); interface.build_lineup / attach_lineup put a robot into a scene; tool_layer.py is the robot tool the model calls;
hands.py holds the four hands as free-floating grippers."""
from .interface import NAMES                         # noqa: F401
