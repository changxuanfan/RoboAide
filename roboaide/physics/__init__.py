"""Physics of the engine. On import: serial MuJoCo compiles in single-threaded processes (serial_compile)."""
from roboaide.physics import serial_compile as _serialcompile

_serialcompile.install()
