from benchmark.home.service import configure
from roboaide.physics import contacts

SCENE_STATE = 'x04'
SETUP = {'settle_s': .7}
MIRROR = 's04/mirror_cabinet_door'
TUBE = 's04/f_shelf_e0_2_body'
REFILL = 'kept_on_bedside_table_00_tissue_pack_1_body'
LAMP = 'lamp_bedside_base_01_obj_00'
TABLE = 'bedside_table_body_01_obj_00'
DRAWER = 'bedside_table_bottomDrawer_01_obj_00'


def bedside_cluster(b):
    # Wake a complete loaded furniture island for the native settle, without
    # requesting incompatible sleep for articles resting on that same island.
    m = b.model
    tab = contacts.table(m, b.data)
    selected = {int(m.body_treeid[m.body(n).id]) for n in (TABLE, DRAWER, REFILL, LAMP)}
    links = [(int(i), int(j)) for i, j in tab.tree[tab.active] if i >= 0 and j >= 0 and i != j]
    while True:
        adjacent = {t for i, j in links if i in selected or j in selected for t in (i, j)}
        if adjacent <= selected:
            break
        selected |= adjacent
    names = {}
    for i, tree in enumerate(m.body_treeid):
        if tree in selected and m.body(i).name:
            names.setdefault(int(tree), m.body(i).name)
    return list(names.values())


def prepare(b, setup):
    configure(b, setup, dict(stage={TUBE: [-2.908, -.342, 1.4838]}, keep=[MIRROR, *bedside_cluster(b)]))
