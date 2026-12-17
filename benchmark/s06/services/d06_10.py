"""Nursery service registration."""

from benchmark.services import measure

from .station import Station, prepare


class ChangeStation(Station):
    def evaluate(self, b):
        done, unsafe = super().evaluate(b)
        # The bottle origin is at its base. Follow the caddy even when it
        # moves. Its inside walls span 280 by 140 mm and rise to 80 mm.
        base = b.data.body("lotion_pump_bottle").xpos
        x, y, z = measure.local(b, "dresser_caddy_caddy", base)
        inside = abs(x) <= .14 and abs(y) <= .07 and 0 <= z <= .08
        return done, unsafe or not inside


begin = ChangeStation
__all__ = ["begin", "prepare"]
SCENE_STATE = "nursery_glider"
OPTIONS = {'robot': 'rby1a', 'setup': 'nursery_glider', 'nursery_service': 'D06-10', 'robot_pose': 'door'}
SETUP = {'outcomes': ['packet'], 'hold': 0.5, 'land': {'cart_diaper_2_body': 'changing_dresser_pad_', 'cart_cream_jar_body': 'changing_dresser_pad_'}}
INITIAL = {"time_of_day": "10:00"}
EPISODES = 1
