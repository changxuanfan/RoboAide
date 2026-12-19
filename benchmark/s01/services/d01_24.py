from .care import offer
from .offered_start import seat


def prepare(b, setup):
    offer(b, 'wc_cupped_rx')
    seat(b, 'oximeter', 'oximeter_base')
