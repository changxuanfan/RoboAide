"""Free-body poses in the child's room shared by both scene variants."""


# Keep the seven played balls seated in the board when it's set on the rug.
def clear_table_edge(b, prefix=""):
    names = ["bingo_board_board"] + [f"bingo_b_{n:02d}_ball" for n in (7, 12, 23, 38, 41, 59, 66)]
    origin = b.data.body(prefix + names[0]).xpos.copy()
    return {name: b.data.body(prefix + name).xpos - origin + (1.77, 0.67, 0.012) for name in names}


BOOKS = {
    "shelf_book_bird_atlas_book": (2.33, 0.56, 0.015, 1, 0, 0, 0),
    "shelf_book_bug_book_book": (2.11, 0.56, 0.015, 1, 0, 0, 0),
}


def drawing_tools(b, prefix=""):
    # The entire bingo set fits on the rug without separating the cage and its load.
    center = b.data.body(prefix + "craft_table_table").xpos.copy()
    return {
        **{
            name.removeprefix(prefix): b.data.body(name).xpos - center + (1.77, 0.68, -0.489)
            for name, _ in b.layout_joints()
            if name.startswith(prefix + "bingo_")
        },
        "p3_ruler_body": (1.11, 1.95, 0.504),
        "drawer_r_set_square_body": (1.41, 1.95, 0.508),
    }
