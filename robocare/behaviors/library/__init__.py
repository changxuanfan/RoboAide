"""Behaviour types of the everyday objects placed in the rooms beyond S01 (counting toys, kitchen and care aids, walking aids,
vital-signs devices, bathroom water, laundry and plants, ...), one module per topic.
Not imported by robocare.behaviors (S01 binds none of them): a room that places such objects imports this package once in its
bindings module, `import robocare.behaviors.library  # noqa: F401  registers the library's behaviour types`, and uses the binding
helpers of each module (bindings_* functions; their defaults are the published object names).
What is real physics and what is computed is stated in each type's docstring.
"""

import importlib
import pkgutil

GROUPS = sorted(m.name for m in pkgutil.iter_modules(__path__))
for _g in GROUPS:
    importlib.import_module(f"{__name__}.{_g}")
