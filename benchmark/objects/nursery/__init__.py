"""S06 devices (behaviour-layer mechanisms of the nursery): crib drop side and base heights, bottle warmer, steriliser, changing dresser,
wipes warmer, diaper pail, crib mobile, humidifier, nursing glider (glide lock), play mat, window curtains. Importing this package registers the S06 behaviour types."""

# fx behaviour types used by S06 rows (water station: WaterDispenser; caddy pump: DosePump), registered with the S06 types
from robocare.behaviors.library import care_aids, living_room_aids

from . import (
    crib,
    curtain,
    diaper_pail,
    dresser,
    glider,
    humidifier,
    mobile,
    play_mat,
    steriliser,
    warmer,
    wipes_warmer,
)
