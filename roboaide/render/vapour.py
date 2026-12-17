"""A local, non-emissive mist volume for vessels that actually emit steam.

The volume has a soft radial falloff. It moves with the measured mouth,
not the viewer. No annotation, texture lookup, light or camera-space layer.
"""

_ACTIVE = {}


def _mist(collection, name):
    import bmesh
    import bpy

    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    mat = bpy.data.materials.new('Condensation')
    mat.use_nodes = True
    mesh.materials.append(mat)
    tree = mat.node_tree
    tree.nodes.clear()
    new, link = tree.nodes.new, tree.links.new
    target = new('ShaderNodeOutputMaterial')
    cloud = new('ShaderNodeVolumeScatter')
    cloud.inputs['Color'].default_value = (.96, .97, 1., 1.)
    link(cloud.outputs[0], target.inputs['Volume'])
    coords = new('ShaderNodeTexCoord').outputs['Generated']
    norm = new('ShaderNodeVectorMath')
    norm.operation = 'DISTANCE'
    link(coords, norm.inputs[0])
    norm.inputs[1].default_value = (.5, .5, .5)
    falloff = new('ShaderNodeMapRange')
    falloff.clamp = True
    falloff.inputs['From Max'].default_value = .47
    falloff.inputs['To Min'].default_value = 2.
    falloff.inputs['To Max'].default_value = 0.
    link(norm.outputs['Value'], falloff.inputs['Value'])
    noise = new('ShaderNodeTexNoise')
    noise.inputs['Scale'].default_value = 3.
    link(coords, noise.inputs['Vector'])
    gain = new('ShaderNodeMath')
    gain.operation = 'MULTIPLY'
    link(noise.outputs['Fac'], gain.inputs[0])
    link(falloff.outputs[0], gain.inputs[1])
    link(gain.outputs[0], cloud.inputs['Density'])
    return obj


def sync(volumes, collection):
    live = set()
    for source in volumes:
        key = source['name']
        if key not in _ACTIVE:
            _ACTIVE[key] = _mist(collection, 'Condensation_' + key)
        live.add(key)
        obj = _ACTIVE[key]
        x, y, z = source['top']
        r = source['radius']
        obj.scale = (r, r, 1.5 * r)
        obj.location = (x, y, z + 1.5 * r)
    for key, obj in _ACTIVE.items():
        obj.hide_render = key not in live
