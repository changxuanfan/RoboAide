"""S01 device surfaces. Keep the authored faces, mounts and simulation state intact.

Declare each required surface before shard selection. Construct it only in the
private rendering scene, on its own physical asset, before visibility indexing.
No HUD, extra lamp, measurement inference, or use of task metadata.
"""


# Local body space in metres. Right x up points out of the surface. Use the
# existing front plate/cover and expose no inactive reading on either instrument.
# (body, object, part, centre, right, up, width, height, expected mount gap)
MOUNTS = {
    # Same calibration as benchmark/s01/data/gl_devices.json. White panel front
    # at x=.068033. Its actual button moves; the pilot stays on the housing.
    'head_unit_call_led': ('bed_head_unit_body_01_obj_00', 'bed_head_unit', 'body_01_obj_00',
                           (.0683, -.42, .122), (0, 1, 0), (0, 0, 1), .0084, .0084, .000267),
    # Outward (-Y) side of the bedroom *frame* in either layout. The two
    # general corridor lamps are neither this pilot nor present in both rooms.
    'corridor_door_light': ('door_frame', 'door_room', 'frame',
                            (0, -.2123, 2.12), (1, 0, 0), (0, 0, 1), .038, .038, .0003),
    # Authored 96 mm dial, UV centre (.5,.5), +Y right, +Z up. The blank band
    # between the humidity legend and needle is clear at rows 211..276 of 600.
    'hygrometer_lcd': ('hygrometer_meter', 'hygrometer', 'meter',
                       (.02262, 0, -.00904), (0, 1, 0), (0, 0, 1), .044, .0104, .00012),
    # Inside the edges of the glossy window, z=.025467. Preserve its bezel.
    'glucometer_lcd': ('glucometer_body_01_obj_00', 'glucometer', 'body_01_obj_00',
                       (-.01982, -.00003, .02559), (0, 1, 0), (-1, 0, 0), .068, .024, .000123),
    # In the 0.462 mm gap between the inclined black back and untouched glass.
    # The independent glass holder moves rigidly with the instrument body.
    'thermometer_lcd': ('thermometer_thermometer_01_obj_00', 'thermometer', 'thermometer_01_obj_00',
                        (-.0145, -.001597, .01542), (0, 1, 0), (-.974564, 0, .224111), .022, .010, .000227),
}


def bind(table, look, worlds):
    """Only deployed S01 output ports. Existing explicit targets always win."""
    from roboaide.behaviors.devices import CallSystem, Display

    assets = {a['body']: (a.get('object'), a.get('part')) for a in look.get('assets', ())}
    for world in worlds:
        for device in getattr(world, 'behaviors', {}).values():
            ports = getattr(device, '_bind', {})
            if isinstance(device, Display):
                keys = (ports.get('screen'),)
            elif isinstance(device, CallSystem):
                keys = ports.get('indicators') or ()
            else:
                continue
            for key in keys:
                if key in table or key not in MOUNTS:
                    continue
                body, obj, part, *_ = MOUNTS[key]
                if assets.get(body) != (obj, part):
                    continue
                lcd = key.endswith('_lcd')
                if lcd != (isinstance(device, Display)):
                    continue
                if key == 'thermometer_lcd' and assets.get('thermometer_thermometer_glass_01_obj_00') != (
                        'thermometer', 'thermometer_glass_01_obj_00'):
                    continue
                # A targeted body is dynamic under shards.dynamic even when fixed.
                sp = dict(body=body, object='care_' + key, care_mount=key)
                if lcd:
                    w, h = MOUNTS[key][6:8]
                    sp.update(text=dict(size=(round(128*w/h), 128)), hide_when_empty=True)
                else:
                    sp.update(emit=4.)
                table[key] = [sp]
