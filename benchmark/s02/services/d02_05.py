from .kitchen import service

SCENE_STATE = "old_person_table_rx"
OPTIONS = {}
SETUP = {"settle_s": 0.72}
INITIAL = {}
EPISODES = 1
prepare = service(5)
