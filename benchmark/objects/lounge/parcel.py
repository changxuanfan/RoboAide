import math

KEY = "key_tagged_mailbox_key"
SPARE = "key_tagged_door_spare_key"
NOTICE = "mail_parcel_notice_sheet"
BILL = "mail_water_bill_sheet"


def prepare(data, episode, origin=(0, 0)):
    """Cross the two tray locations and stack orders before the ordinary settle."""
    flat = math.sqrt(0.5)
    for i, body in enumerate((KEY, SPARE)):
        x = (5.352, 5.398)[i ^ (episode % 2)]
        data.joint(body + "_free").qpos[:] = [x + origin[0], 1.570 + origin[1], 1.1092, flat, flat, 0, 0]
    # Both sheets above the support. In the standard room the bill falls under the box.
    covered = (episode // 2) % 2
    data.joint(BILL + "_free").qpos[2] = 0.87525 if covered else 0.87114
    data.joint(NOTICE + "_free").qpos[2] = 0.87120 if covered else 0.87525
    # Free one bay of the two-letter rack. Preserve the displaced envelope on the bench.
    data.joint("mail_letter_2_body_free").qpos[:] = [7.841 + origin[0], 1.748 + origin[1], 0.454, flat, flat, 0, 0]
