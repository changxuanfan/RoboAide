from libc.math cimport sqrt


def proxies_current(const Py_ssize_t[::1] sources, const Py_ssize_t[::1] targets,
                    const double[:, ::1] pos, const double[:, ::1] quat, const double[:, ::1] size,
                    const unsigned char[::1] sameframe, const double[::1] previous):
    """Compare the original skin blocks with their last projected poses in place."""
    cdef Py_ssize_t i, j, g, n = sources.shape[0]
    if previous.shape[0] != 10*n or targets.shape[0] != n:
        return False
    for i in range(n):
        if sameframe[targets[i]]:
            return False
        g = sources[i]
        for j in range(3):
            if pos[g, j] != previous[3*i + j] or size[g, j] != previous[7*n + 3*i + j]:
                return False
        for j in range(4):
            if quat[g, j] != previous[3*n + 4*i + j]:
                return False
    return True


def medium_active(const int[::1] awake, const Py_ssize_t[::1] bodies, const double[::1] velocity,
                  const Py_ssize_t[::1] free, bint moving_only, double linear, double angular):
    """Use the same three-component norm and strict thresholds as the Python drag hook."""
    cdef Py_ssize_t j, i
    cdef double x, y, z
    for j in range(bodies.shape[0]):
        if awake[bodies[j]]:
            break
    else:
        return False
    if not moving_only or free.shape[0] == 0:
        return True
    for j in range(free.shape[0]):
        i = free[j]
        x, y, z = velocity[i], velocity[i+1], velocity[i+2]
        if sqrt(x*x + y*y + z*z) > linear:
            return True
        x, y, z = velocity[i+3], velocity[i+4], velocity[i+5]
        if sqrt(x*x + y*y + z*z) > angular:
            return True
    return False


def held_controls(const double[::1] ctrl, const Py_ssize_t[::1] selected, const double[::1] last):
    cdef Py_ssize_t i
    cdef double value
    if selected.shape[0] != last.shape[0]:
        return False
    for i in range(selected.shape[0]):
        value = ctrl[selected[i]]
        if value != last[i] or (value == 0. and signbit(value) != signbit(last[i])):
            return False
    return True
