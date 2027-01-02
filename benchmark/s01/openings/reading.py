from .care import place


def clear_table(b):
    from benchmark.s01.setups import OverbedTable

    OverbedTable.put_breakfast_on_cabinet(b)
    place(b, "egg", [0.195, -2.4, 0.774])
    # Reserve the work surface without deleting or moving props in the episode.
    place(b, "milk_box", [0.096, -2.39, 0.742, 1.0, 0.0, 0.0, 0.0])
    place(b, "bread_roll", [0.439, -2.395, 0.742, 0.7071067811865476, 0.0, 0.0, 0.7071067811865476])


def prepare(b, setup):
    clear_table(b)
    place(b, "newspaper1", [1.11, -1.23, 0.002, 1.0, 0.0, 0.0, 0.0])
