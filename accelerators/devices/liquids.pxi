def liquid_mass_current(dict bodies, dict contents, dict density):
    """Certify single-vessel bodies only. Leave all writes, compound
    bodies and exceptional mixtures to the normal ordered mass pass.
    """
    cdef dict entry, c, mix
    cdef object names, key, kind, volume, amount, mass
    for entry in bodies.values():
        names, key = entry["names"], entry["key"]
        if len(names) != 1 or key is None or len(key) != 1:
            return False
        c = contents[names[0]]
        volume = c["V"]
        if volume != key[0][0]:
            return False
        if volume <= 0:
            if key[0][1] != 0.:
                return False
        else:
            mix = c["mix"]
            if len(mix) != 1:
                return False
            for kind, amount in mix.items():
                mass = amount * density.get(kind, 1000.) * 1e-3
                if mass != key[0][1]:
                    return False
    return True


def containers_at_rest(dict contents, dict geometry, dict boiled, retained):
    """Prove the whole container pass is an identity, before any side effect.
    Use live fields, not the previous controller outputs. A spill or boil
    can feed a later vessel and requires the complete ordered pass.
    """
    cdef object name, z, tilt, volume, capacity
    cdef dict c, st
    for name, c in contents.items():
        if boiled.get(name):
            return False
        if c["pos"] is None:
            continue
        z = c["axis"][2]
        tilt = 0. if z >= 1. else math.acos(max(-1., min(1., z)))
        if c["pouring"] is not False or c["tilt"] != tilt:
            return False
        volume = c["V"]
        if volume <= 0 or c["closed"]:
            continue
        st = geometry[name]
        if st["drain"] or "overflow_point" in st:
            continue
        capacity = retained(st["r"], st["h"], tilt)
        if not volume - capacity * 1e3 <= 1e-7:
            return False
    return True


def liquid_inertia(initial, double empty_mass, empty_offset, parts, center):
    """Apply the parallel-axis theorem directly to the nine entries.
    Keep NumPy's three-component dot and the original accumulation order.
    """
    cdef object result = initial.copy()
    cdef double[:, ::1] matrix = result
    cdef const double[::1] delta = empty_offset, axis
    cdef double norm, mass, r, level, axial, radial, unit, value
    cdef object offset, a, pos
    cdef int i, j
    norm = float(empty_offset @ empty_offset)
    for i in range(3):
        for j in range(3):
            unit = 1. if i == j else 0.
            matrix[i,j] += empty_mass * (norm*unit - delta[i]*delta[j])
    for mass, pos, a, r, level in parts:
        axis = a
        axial = 0.5 * mass * r * r
        radial = mass * (3. * r * r + level * level) / 12.
        offset = pos - center
        norm = float(offset @ offset)
        delta = offset
        for i in range(3):
            for j in range(3):
                unit = 1. if i == j else 0.
                value = matrix[i,j] + radial*unit
                value += (axial-radial) * (axis[i]*axis[j])
                matrix[i,j] = value + mass * (norm*unit - delta[i]*delta[j])
    return result
