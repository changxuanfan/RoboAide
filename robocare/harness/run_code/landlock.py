# Adapted from RoboTeam, roboteam/harness/shared/landlock.py.
# MIT License, Copyright (c) 2026 The RoboTeam Authors.
"""Enforce the offline worker's allowlist with Linux Landlock ABI 4+ and seccomp."""

import ctypes
import ctypes.util
import os
import stat
import sys

CREATE_RULESET, ADD_RULE, RESTRICT_SELF = 444, 445, 446  # Same number on x86_64 and arm64.
PATH_BENEATH = 1
PR_SET_NO_NEW_PRIVS = 38
EXECUTE, WRITE_FILE, READ_FILE, READ_DIR = 1 << 0, 1 << 1, 1 << 2, 1 << 3
REMOVE_DIR, REMOVE_FILE = 1 << 4, 1 << 5
MAKE_DIR, MAKE_REG, REFER = 1 << 7, 1 << 8, 1 << 13
TRUNCATE, IOCTL_DEV = 1 << 14, 1 << 15
FILE_ONLY = EXECUTE | WRITE_FILE | READ_FILE | TRUNCATE | IOCTL_DEV
READ = READ_FILE | READ_DIR
ACCESS = {"read": READ, "interpreter": READ | EXECUTE}
BIND_TCP, CONNECT_TCP = 1 << 0, 1 << 1
SCOPE_ABSTRACT_UNIX, SCOPE_SIGNAL = 1 << 0, 1 << 1
NETWORK_ABI = 4


def access_for(mode, fs):
    """Workers share regular image files with the host. Disallow special files and symlinks."""
    if mode == "cleanup":
        return fs & (READ | REMOVE_DIR | REMOVE_FILE)
    if mode == "write":
        return fs & (READ | WRITE_FILE | TRUNCATE | REMOVE_DIR | REMOVE_FILE | MAKE_DIR | MAKE_REG | REFER)
    if mode not in ACCESS:
        raise ValueError("Unknown filesystem permission: %r" % (mode,))
    return ACCESS[mode]


# What Landlock does not mediate, closed with seccomp for both harnesses' Linux Landlock shells:
# sockets (an existing named Unix socket, UDP, abstract sockets), signals and tracing of other
# processes, namespaces and mounts, and metadata changes.
DENIED_SYSCALLS = (
    "sched_setaffinity",
    "link",
    "linkat",
    "socket",
    "socketpair",
    "socketcall",
    "connect",
    "bind",
    "listen",
    "accept",
    "accept4",
    "sendmsg",
    "recvmsg",
    "sendto",
    "recvfrom",
    "sendmmsg",
    "recvmmsg",
    "io_uring_setup",
    "io_uring_enter",
    "io_uring_register",
    "ptrace",
    "process_vm_readv",
    "process_vm_writev",
    "pidfd_getfd",
    "pidfd_send_signal",
    "kill",
    "tkill",
    "tgkill",
    "rt_sigqueueinfo",
    "rt_tgsigqueueinfo",
    "mount",
    "umount2",
    "pivot_root",
    "setns",
    "unshare",
    "setsid",
    "setpgid",
    "open_by_handle_at",
    "bpf",
    "perf_event_open",
    # Scheduling and memory placement of other processes.
    "ioprio_set",
    "process_madvise",
    "process_mrelease",
    "migrate_pages",
    "move_pages",
    # Landlock does not mediate these metadata changes, including on newer ABIs.
    "chmod",
    "fchmod",
    "fchmodat",
    "fchmodat2",
    "chown",
    "fchown",
    "lchown",
    "fchownat",
    "chown32",
    "fchown32",
    "lchown32",
    "setxattr",
    "lsetxattr",
    "fsetxattr",
    "removexattr",
    "lremovexattr",
    "fremovexattr",
    "utime",
    "utimes",
    "futimesat",
    "utimensat",
    "utimensat_time64",
)

SELF_ONLY_SYSCALLS = (b"prlimit64", b"sched_setscheduler", b"sched_setparam", b"sched_setattr")
DENY = 0x00050001  # SCMP_ACT_ERRNO(EPERM)


def seccomp_filter():
    """Block networking and host process access before executing user code."""
    name = ctypes.util.find_library("seccomp")
    if not name:
        raise RuntimeError("libseccomp is required for Landlock isolation")
    library = ctypes.CDLL(name, use_errno=True)
    library.seccomp_init.argtypes = [ctypes.c_uint32]
    library.seccomp_init.restype = ctypes.c_void_p
    library.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    library.seccomp_syscall_resolve_name.restype = ctypes.c_int
    library.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    library.seccomp_rule_add.restype = ctypes.c_int

    class ArgCompare(ctypes.Structure):
        _fields_ = [
            ("arg", ctypes.c_uint),
            ("op", ctypes.c_uint),
            ("datum_a", ctypes.c_uint64),
            ("datum_b", ctypes.c_uint64),
        ]

    library.seccomp_rule_add_array.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_uint,
        ctypes.POINTER(ArgCompare),
    ]
    library.seccomp_rule_add_array.restype = ctypes.c_int
    library.seccomp_load.argtypes = [ctypes.c_void_p]
    library.seccomp_load.restype = ctypes.c_int
    library.seccomp_release.argtypes = [ctypes.c_void_p]
    context = library.seccomp_init(0x7FFF0000)  # SCMP_ACT_ALLOW
    if not context:
        raise RuntimeError("seccomp_init failed")
    try:
        for name in DENIED_SYSCALLS:
            number = library.seccomp_syscall_resolve_name(name.encode())
            if name == "fchmodat2" and number < 0:
                number = 452  # x86_64/aarch64: old libseccomp, newer kernel.
            if number >= 0 and library.seccomp_rule_add(context, DENY, number, 0):
                raise RuntimeError("Cannot enforce syscall restriction: " + name)
        # Keep native numeric threads, but disallow subprocesses. ENOSYS on
        # clone3 makes libc use clone, where the thread flag is inspectable.
        for call in (b"fork", b"vfork", b"clone3"):
            number = library.seccomp_syscall_resolve_name(call)
            if call == b"clone3" and number < 0:
                number = 435
            action = 0x00050026 if call == b"clone3" else DENY
            if number >= 0 and library.seccomp_rule_add(context, action, number, 0):
                raise RuntimeError("Cannot enforce single-process execution")
        # Argument 0 selects the process, 0 being the caller. glibc and BLAS read their own limits this way.
        for call in SELF_ONLY_SYSCALLS:
            number = library.seccomp_syscall_resolve_name(call)
            other = ArgCompare(0, 1, 0, 0)  # SCMP_CMP_NE
            if number >= 0 and library.seccomp_rule_add_array(context, DENY, number, 1, ctypes.byref(other)):
                raise RuntimeError("Cannot restrict process limits")
        number = library.seccomp_syscall_resolve_name(b"setpriority")
        for argument in (0, 1):  # PRIO_PROCESS is 0. Groups and users include the host.
            other = ArgCompare(argument, 1, 0, 0)
            if number >= 0 and library.seccomp_rule_add_array(context, DENY, number, 1, ctypes.byref(other)):
                raise RuntimeError("Cannot restrict process priority")
        number = library.seccomp_syscall_resolve_name(b"clone")
        no_thread = ArgCompare(0, 7, 0x10000, 0)
        if number < 0 or library.seccomp_rule_add_array(context, DENY, number, 1, ctypes.byref(no_thread)):
            raise RuntimeError("Cannot restrict clone to threads")
        if library.seccomp_load(context):
            raise RuntimeError("Cannot install seccomp restrictions")
    finally:
        library.seccomp_release(context)


def abi():
    """The kernel's Landlock ABI version, or 0 when it is unavailable."""
    if not sys.platform.startswith("linux"):
        return 0
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    version = libc.syscall(CREATE_RULESET, None, ctypes.c_size_t(0), ctypes.c_uint32(1))
    return max(int(version), 0)


def restrict(rules):
    """Grant only the supplied paths. Neither TCP direction has any allowed ports."""
    version = abi()
    if version < NETWORK_ABI:
        raise OSError("Landlock ABI %d lacks network rules; refusing to run unconfined" % version)
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    fs = (1 << 15) - 1
    if version >= 5:
        fs |= IOCTL_DEV
    scoped = SCOPE_ABSTRACT_UNIX | SCOPE_SIGNAL if version >= 6 else 0
    attr = (ctypes.c_uint64 * 3)(fs, BIND_TCP | CONNECT_TCP, scoped)
    size = 24 if version >= 6 else 16
    ruleset = libc.syscall(CREATE_RULESET, ctypes.byref(attr), ctypes.c_size_t(size), ctypes.c_uint32(0))
    if ruleset < 0:
        raise OSError(ctypes.get_errno(), "landlock_create_ruleset failed")

    class PathBeneath(ctypes.Structure):
        _pack_ = 1
        _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]

    try:
        for path, mode in rules:
            try:
                fd = os.open(path, os.O_PATH | os.O_NOFOLLOW | os.O_CLOEXEC)
            except OSError:
                continue  # Not there now: nothing to grant.
            try:
                kind = os.fstat(fd).st_mode
                if stat.S_ISLNK(kind):
                    continue  # Never grant a link's target under the link's name.
                access = access_for(mode, fs)
                if not stat.S_ISDIR(kind):
                    access &= FILE_ONLY
                rule = PathBeneath(access & fs, fd)
                if (
                    libc.syscall(
                        ADD_RULE,
                        ctypes.c_int(ruleset),
                        ctypes.c_int(PATH_BENEATH),
                        ctypes.byref(rule),
                        ctypes.c_uint32(0),
                    )
                    < 0
                ):
                    raise OSError(ctypes.get_errno(), "landlock_add_rule failed for " + path)
            finally:
                os.close(fd)

        if libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), "PR_SET_NO_NEW_PRIVS failed")
        if libc.syscall(RESTRICT_SELF, ctypes.c_int(ruleset), ctypes.c_uint32(0)) < 0:
            raise OSError(ctypes.get_errno(), "landlock_restrict_self failed")
    finally:
        os.close(ruleset)
