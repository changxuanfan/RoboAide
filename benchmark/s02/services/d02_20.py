SCENE_STATE = "old_person_table"
OPTIONS = {}
SETUP = {"settle_s": 0.72}
INITIAL = {}
EPISODES = 1


def prepare(backend, setup):
    # The room starts after the steep, at room temperature. Initialize the brew
    # clock as well as the liquid kind, so the device displays the same tea.
    backend.sim.behaviors['tea_press_upper'].set_initial_liquid(.04, 22., kind='tea')
    backend.sim.behaviors['tea_press'].s.update(steep_s=60., steep_eff_s=60.)
