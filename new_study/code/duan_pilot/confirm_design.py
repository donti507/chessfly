"""Fixed HTTA v1.1 design shared by the CPU worker and offline statistics."""
from dataclasses import replace
from . import grid

LABEL = "HTTA v1.1 CONFIRMATION"
PARTS = {"H3": ("A", "B"), "H4": ("C", "Ceq")}
MODELS = PARTS["H3"] + PARTS["H4"]
SEEDS = tuple(range(10, 20))
TARGETS = ("fafb", "mcns", "banc", "fafb_buhmann", "fafb_unfiltered",
           "banc_v626", "mcns_neuprint")
HTTA = "HTTA-6-meanstd"
METHODS = ("no_refit", "CTIN-static", HTTA, "oracle")
DRAWS = 1000
RANDOM_STATE = 11019
B2_NAME = "C_lr_0.01_bias_0.5"


def setting(model):
    if model not in MODELS:
        raise ValueError(model)
    if model != "Ceq":
        return grid.Setting(model, model)
    winner, = (s for s in grid.EFFORT if s.name == B2_NAME)
    expected = grid.Setting("C", "Ceq", 3000, .01, .5, relative_floor=True)
    if replace(winner, name="Ceq") != expected:
        raise ValueError("B2 settings differ from fixed Ceq protocol")
    return expected
