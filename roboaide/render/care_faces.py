"""S01 device surfaces. Keep the authored faces, mounts and simulation state intact.

Declare each required surface before shard selection. Construct it only in the
private rendering scene, on its own physical asset, before visibility indexing.
No HUD, extra lamp, measurement inference, or use of task metadata.
"""

import math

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


def _anchored(objects, holder, points, normal, gap):
    """Every sample must have backing on the same actual face, including at corners."""
    from mathutils.bvhtree import BVHTree
    for mesh in objects:
        if mesh.type != 'MESH' or mesh.hide_render or not mesh.data.polygons:
            continue
        mat = mesh.matrix_local.copy()
        parent = mesh.parent
        while parent is not None and parent != holder:
            mat = parent.matrix_local @ mat
            parent = parent.parent
        if parent != holder:
            continue
        tree = BVHTree.FromPolygons([mat @ v.co for v in mesh.data.vertices],
                                    [list(poly.vertices) for poly in mesh.data.polygons])
        for point in points:
            _, axis, _, distance = tree.ray_cast(point, -normal, gap + .00006)
            if distance is None or abs(distance - gap) > .00005 or axis.dot(normal) < .995:
                break
        else:
            return mesh.name
    return None


def prepare(look, holders, h_objs):
    """Mount once. A malformed asset leaves its required selector unresolved."""
    import bpy
    from mathutils import Vector
    by_body = {a['body']: i for i, a in enumerate(look.get('assets', ()))}
    for key, layout in MOUNTS.items():
        group = (look.get('targets') or {}).get(key, [])
        if not isinstance(group, list) or len(group) != 1 or group[0].get('care_mount') != key:
            continue
        sp = group[0]
        body, obj, part, center, right, up, w, h, gap = layout
        if sp.get('body') != body or body not in by_body or sp.get('object') != 'care_' + key:
            continue
        i = by_body[body]
        asset = look['assets'][i]
        if (asset.get('object'), asset.get('part')) != (obj, part) or not h_objs[i] or holders[i] is None:
            continue
        center, u, v = Vector(center), Vector(right), Vector(up)
        normal = u.cross(v).normalized()
        lcd = key.endswith('_lcd')
        uv = [(-1, -1), (1, -1), (1, 1), (-1, 1)] if lcd else [
            (math.cos(k * math.tau/32), math.sin(k * math.tau/32)) for k in range(32)]
        points = [center + u * (x*w/2) + v * (y*h/2) for x, y in uv]
        anchor = _anchored(h_objs[i], holders[i], [center, *points], normal, gap)
        if not anchor:
            continue
        mesh = bpy.data.meshes.new(sp['object'])
        mesh.from_pydata(points, [], [list(range(len(points)))])
        mesh.update()
        face = bpy.data.objects.new(sp['object'], mesh)
        face.parent = holders[i]
        holders[i].users_collection[0].objects.link(face)
        h_objs[i].append(face)
        face['mounted_on'] = anchor
        sp['object'] = face.name
        mat = bpy.data.materials.new(face.name)
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes['Principled BSDF']
        bsdf.inputs['Roughness'].default_value = .31 if lcd else .19
        if lcd:
            layer = mesh.uv_layers.new(name='Display')
            for loop in mesh.loops:
                x, y = uv[loop.vertex_index]
                layer.data[loop.index].uv = ((x+1)/2, (y+1)/2)
            tex = mat.node_tree.nodes.new('ShaderNodeTexImage')
            tex.name = 'vt_image'
            # Reflective LCD. Existing text_image() writes only the real port
            # string. Do not make the digits visible in an unlit room.
            mat.node_tree.links.new(tex.outputs['Color'], bsdf.inputs['Base Color'])
        else:
            bsdf.inputs['Base Color'].default_value = (.085, .015, .008, 1.)
        mesh.materials.append(mat)
