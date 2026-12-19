from benchmark.home.openings import configure

from .apartment import PHONE

CASE = 's03/f_glasses_case_0_body'


def prepare(b, setup):
    configure(b, setup, dict(stage={PHONE: [.264, 2.373, .45476],
                                    CASE: [.157, 2.446, .369, .7071067811865476, 0., 0., .7071067811865475]},
                             keep=['dish_towel_body', 'shoe_bench_E_drawer_2', 'pack_soap_pack',
                                   'in_shoe_bench_drawer_01_sponge_3_body',
                                   'in_shoe_bench_drawer_06_sponge_2_body'], hinge=1.62))
