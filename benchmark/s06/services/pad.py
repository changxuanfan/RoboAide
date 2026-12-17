"""Count all independently loaded mattress cells at the requested changing pad."""
from benchmark.services import measure

from .apartment import Transfer, prepare

__all__ = ["PadTransfer", "prepare"]


class PadTransfer(Transfer):
    def initialize(self, b):
        super().initialize(b)
        cell_names = [b.model.body(i).name for i in range(b.model.nbody)
                      if b.model.body(i).name.startswith("s06/changing_dresser_pad_c")]
        if not cell_names:
            raise ValueError("No pad")
        cells = measure.mask(b.model, *cell_names)
        self.groups = [(name, obj, mask, cells if name in self.setup["pad_items"] else dst, weight, tag)
                       for name,obj,mask,dst,weight,tag in self.groups]

    def evaluate(self, b):
        ok,bad=super().evaluate(b)
        if ok and len(self.setup["pad_items"])>1:
            import numpy as np
            left,right=(b.data.body(name).xipos for name in self.setup["pad_items"])
            ok = np.linalg.norm(left[:2]-right[:2]) > .08
        return ok,bad
