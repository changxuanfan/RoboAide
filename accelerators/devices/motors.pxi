import numpy as np

# Small motor groups. Keep controller state and scheduling in the robot driver.

def position_group(double[::1] ctrl, const double[::1] bias, const double[::1] damping,
                   const int[::1] dof, const long[::1] act,
                   const double[::1] target, const double[::1] velocity,
                   const double[::1] kp, const double[::1] kv):
    """TIAGo position groups with live gravity, Coriolis and damping feed-forward."""
    cdef Py_ssize_t i, j
    cdef double ff
    for i in range(act.shape[0]):
        j = dof[i]
        ff = bias[j] + damping[j] * velocity[i]
        ctrl[act[i]] = target[i] + (kv[i] * velocity[i] + ff) / kp[i]


def hold_joints(driver, dict ff, dict speed, double ratio):
    """RBY1A joint holds, including the bounded integral and relaxed modes."""
    cdef double[::1] ctrl = driver.data.ctrl
    cdef const double[::1] qpos = driver.data.qpos, bias = driver.data.qfrc_bias
    cdef double delta = driver.dt
    cdef dict mode = driver.mode, groups = driver.group_of, limits = driver.limits, gains = driver.gains
    cdef dict integ = driver.integ, hold = driver.hold, qadr = driver.qadr, vadr = driver.vadr
    cdef dict apos = driver.apos, aff = driver.aff
    cdef object name
    cdef double kp, kv, e, err, extra, i, h, b, q
    for name in driver.jid:
        b = bias[<int>vadr[name]]
        e = limits[name]["effort"]
        q = qpos[<int>qadr[name]]
        if mode[groups[name]] == "position":
            kp, kv = gains[name]
            h = hold[name]
            err = h - q
            i = <double>integ[name] + ratio * kp * err * delta
            i = min(max(i, -0.5 * e), 0.5 * e)
            integ[name] = i
            extra = b + <double>ff.get(name, 0.) + kv * <double>speed.get(name, 0.) + i
            ctrl[<int>apos[name]] = h + extra / kp
            ctrl[<int>aff[name]] = 0.
        else:
            ctrl[<int>apos[name]] = q
            ctrl[<int>aff[name]] = min(max(b + <double>ff.get(name, 0.), -e), e)


def motor_pd(double[::1] ctrl, const double[::1] q, const double[::1] v,
             const int[::1] qa, const int[::1] va, const long[::1] act,
             commands, const double[::1] drive=None, const double[::1] hard=None,
             const double[::1] cap=None, double backdrive=0.):
    """G1 scalar PD law. Only hand groups have back-drive limits and optional caps."""
    cdef object c
    cdef Py_ssize_t i
    cdef double torque, speed, top
    if drive is not None and hard is None:
        raise ValueError("Hand motors need both drive and back-drive limits")
    for i in range(act.shape[0]):
        if commands is None:
            ctrl[act[i]] = 0.
            continue
        c = commands[i]
        if drive is None and c.mode != 1:
            ctrl[act[i]] = 0.
            continue
        speed = v[va[i]]
        torque = (<double>c.tau + <double>c.kp * (<double>c.q - q[qa[i]])
                  + <double>c.kd * (<double>c.dq - speed))
        if drive is not None:
            top = hard[i] if torque * speed < 0 and abs(speed) > backdrive else drive[i]
            if cap is not None:
                top = min(top, cap[i])
            torque = min(max(torque, -top), top)
        ctrl[act[i]] = torque


cdef inline double motor_clip(double x, double low, double high) noexcept:
    """Match maximum followed by minimum, including ties and NaN bounds."""
    if x <= low or low != low:
        x = low
    if x >= high or high != high:
        x = high
    return x


def limit_joints(const double[:] prev, const double[:] target, const double[:] velocity,
                 const double[:] vmax, double dt):
    """Compute the trajectory step and rate together, keeping the 1e-12 boundary."""
    cdef Py_ssize_t i, n = target.shape[0]
    cdef double gap, step, limit
    q, v = np.empty(n), np.empty(n)
    cdef double[::1] pos = q, vel = v
    for i in range(n):
        gap = target[i] - prev[i]
        limit = vmax[i] * dt
        step = motor_clip(gap, -limit, limit)
        pos[i] = prev[i] + step
        vel[i] = step / dt if abs(gap) > limit + 1e-12 else motor_clip(velocity[i], -vmax[i], vmax[i])
    return q, v


def limit_base(const double[:] current, const double[:] target, const double[:] lo, const double[:] hi,
               const double[:] amin, const double[:] amax, space, double dt):
    """Clip per axis, then apply the combined limit before the acceleration ramp."""
    cdef int i, mask = 0
    cdef double norm, scale
    limited, new = np.empty(3), np.empty(3)
    cdef double[::1] u = limited, v = new
    for i in range(3):
        u[i] = motor_clip(target[i], lo[i], hi[i])
        if abs(u[i]) > 1e-9:
            mask |= 1 << i
    if mask & (mask-1):
        cap = space.get(("", "x", "y", "xy", "z", "xz", "yz", "xyz")[mask])
        if cap:
            norm = np.linalg.norm(limited)
            if norm > cap:
                scale = cap / norm
                for i in range(3):
                    u[i] *= scale
    for i in range(3):
        v[i] = current[i] + motor_clip(u[i] - current[i], amin[i]*dt, amax[i]*dt)
    return limited, new


def cubic_sample(const double[:] q0, const double[:] v0, const double[:] q1, const double[:] v1,
                 double h, double a, double b, double c, double d, double e, double f, double g, double k):
    """Evaluate the two Hermite polynomials in the controller's arithmetic order."""
    cdef Py_ssize_t i, n = q0.shape[0]
    q, v = np.empty(n), np.empty(n)
    cdef double[::1] pos = q, vel = v
    for i in range(n):
        pos[i] = a*q0[i] + b*v0[i] + c*q1[i] + d*v1[i]
        vel[i] = (e*q0[i] + f*v0[i] + g*q1[i] + k*v1[i]) / h
    return q, v
