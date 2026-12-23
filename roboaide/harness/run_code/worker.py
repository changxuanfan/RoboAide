# Adapted from main(), drop_capabilities() and standard_stream() of RoboTeam (github.com/changxuanfan/RoboTeam) roboteam/harness/shared/tool_worker.py.
# License: MIT License, Copyright (c) 2026 The RoboTeam Authors. Changes: the access table is derived from the episode folder given on the
# command line; it runs one piece of Python and opens no shell.
"""Worker process for programs the robot model writes: first locks itself into Landlock + seccomp, then runs the program. The trusted side
(the sim server) starts one for every run_code call.

    <system python> -I worker.py --workspace <episode>/workspace_robot --env <separate Python environment>      stdin: {"code": "..."}

Access table (Landlock, allowed by path; everything not listed is invisible):
    writable   the episode's robot workspace (including the images taken, images/)
    read-only  the separate Python environment (no mujoco), /usr /lib /lib64 /etc/ld.so.cache (interpreter and system libraries)
    closed     everything else: the repository (including every task's private.yaml), the rest of the episode folder, the home directory,
               the data disk, /tmp, anything outside /proc; no network at all (Landlock's TCP rules + seccomp forbidding every socket)
seccomp also forbids: signalling other processes, ptrace, namespaces, changing owners and so on. The environment is cleared down to PATH /
LANG / TMPDIR.
Without Landlock network rules (ABI < 4) or libseccomp it fails outright; it never runs unrestricted. Standard library only.
"""
import ctypes
import json
import os
import re
import resource
import socket
import stat
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_LIMIT = 200_000


def drop_capabilities():
    class Header(ctypes.Structure):
        _fields_ = [('version', ctypes.c_uint32), ('pid', ctypes.c_int)]

    class Data(ctypes.Structure):
        _fields_ = [('effective', ctypes.c_uint32), ('permitted', ctypes.c_uint32), ('inheritable', ctypes.c_uint32)]
    libc = ctypes.CDLL(None, use_errno=True)
    header, data = Header(0x20080522, 0), (Data * 2)()
    if libc.capset(ctypes.byref(header), ctypes.byref(data)):
        raise RuntimeError('Cannot drop worker capabilities')


def standard_stream(fd):
    kind = os.fstat(fd).st_mode
    if stat.S_ISFIFO(kind):
        return True
    if not stat.S_ISSOCK(kind):
        return False
    try:
        with socket.socket(fileno=os.dup(fd)) as stream:
            return (stream.family == socket.AF_UNIX and stream.getsockopt(socket.SOL_SOCKET, socket.SO_TYPE) == socket.SOCK_STREAM
                    and not stream.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN) and stream.getsockname() in ('', b'') and stream.getpeername() in ('', b''))
    except OSError:
        return False


def access_table(workspace, env):
    table = {workspace: 'write', env: 'read', '/usr': 'read', '/etc/ld.so.cache': 'read'}
    for p in ('/lib', '/lib64', '/bin'):
        if os.path.isdir(p) and not os.path.islink(p):
            table[p] = 'read'
    return table


GPU_SHARED = ('/dev/nvidiactl', '/dev/nvidia-uvm', '/dev/nvidia-uvm-tools', '/dev/nvidia-modeset')
GPU_READ = ('/proc/devices', '/proc/sys/vm/mmap_min_addr', '/proc/driver/nvidia', '/sys/devices', '/sys/bus/pci', '/sys/module/nvidia', '/proc/cpuinfo', '/proc/meminfo', '/proc/stat', '/sys/devices/system/cpu')


def gpu_device(uuid, minor):
    """Only a single data node selected by the trusted host. Never accept a path."""
    if not re.fullmatch(r'GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}', uuid):
        raise ValueError('Expected a full NVIDIA GPU UUID')
    if not re.fullmatch(r'[0-9]{1,7}', minor):
        raise ValueError('Expected a numeric NVIDIA minor number')
    return uuid, f'/dev/nvidia{int(minor)}'


def main():
    a = sys.argv[1:]
    net = gpu = None
    timeout = 120
    if len(a) >= 4 and '--net' in a:                                # networked tier: --net port [--timeout seconds] [--gpu UUID MINOR]
        net = int(a[a.index('--net') + 1])
        if '--gpu' in a:
            pos = a.index('--gpu') + 1
            if pos + 2 != len(a):
                raise ValueError('Expected --gpu UUID MINOR as final arguments')
            gpu = gpu_device(*a[pos:])
        if '--timeout' in a:
            timeout = int(a[a.index('--timeout') + 1])
        a = a[:4]
    if len(a) != 4 or a[0] != '--workspace' or a[2] != '--env' or not sys.platform.startswith('linux'):
        raise ValueError('usage: worker.py --workspace DIR --env DIR [--net PORT [--timeout S] [--gpu UUID MINOR]]')
    workspace, env = os.path.realpath(a[1]), os.path.realpath(a[3])
    if net is not None:
        return main_net(workspace, env, net, gpu, timeout)
    if any(not standard_stream(fd) for fd in (0, 1, 2)):          # an inherited plain file descriptor would bypass the checks on opening files
        raise ValueError('standard descriptors must be pipes')
    sys.path.insert(0, HERE)
    from landlock import abi, allowlist, restrict, seccomp_filter
    request = json.loads(sys.stdin.buffer.read(6 * CODE_LIMIT))
    code = request.get('code')
    if not isinstance(code, str) or not 0 < len(code.encode()) <= CODE_LIMIT:
        raise ValueError('invalid code')
    python = os.path.join(env, 'bin', 'python')
    tmp = os.path.join(workspace, 'tmp')
    os.makedirs(tmp, exist_ok=True)
    rules = allowlist(access_table(workspace, env), read=['/dev/urandom'], write=['/dev/null'])
    os.closerange(3, resource.getrlimit(resource.RLIMIT_NOFILE)[0])
    os.environ.clear()
    os.environ.update(PATH=os.path.join(env, 'bin') + ':/usr/bin:/bin', LANG='C.UTF-8', TMPDIR=tmp, HOME=workspace, MPLCONFIGDIR=tmp, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CPU, (request.get('cpu_s', 20), request.get('cpu_s', 20) + 2))
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
    resource.setrlimit(resource.RLIMIT_FSIZE, (64 << 20, 64 << 20))
    seccomp_filter(abi())
    restrict(rules)
    drop_capabilities()
    os.chdir(workspace)
    os.execve(python, [python, '-I', '-c', code], dict(os.environ))


def main_net(workspace, env, port, gpu, timeout):
    """Networked tier: TCP may connect only to the local filtering proxy's port (Landlock port rules + seccomp keeping only AF_INET stream
    sockets); packages install into .pkgs in the workspace (PIP_TARGET, with PYTHONPATH pointing there), and caches and HOME are in the
    workspace; GPU devices optionally passed through. The environment is cleared down to the variables below."""
    if any(not standard_stream(fd) for fd in (0, 1, 2)):
        raise ValueError('standard descriptors must be pipes')
    sys.path.insert(0, HERE)
    from landlock import abi, allowlist, restrict, seccomp_filter
    request = json.loads(sys.stdin.buffer.read(6 * CODE_LIMIT))
    code = request.get('code')
    if not isinstance(code, str) or not 0 < len(code.encode()) <= CODE_LIMIT:
        raise ValueError('invalid code')
    python = os.path.join(env, 'bin', 'python')
    dirs = {k: os.path.join(workspace, v) for k, v in dict(tmp='tmp', pkgs='.pkgs', cache='.cache', home='.home').items()}
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
    table = access_table(workspace, env)
    for p in ('/etc/ssl', '/etc/ca-certificates', '/etc/pki', '/etc/os-release', '/etc/debian_version', '/etc/lsb-release', '/etc/mime.types', '/etc/localtime',
              # system files pip / curl read (not passwd, hosts and the like)
              '/etc/timezone', '/etc/protocols', '/etc/services', '/etc/ld.so.conf', '/etc/ld.so.conf.d', '/etc/alternatives'):
        if os.path.exists(p) and not os.path.islink(p):
            table[p] = 'read'
        elif os.path.islink(p) and os.path.exists(os.path.realpath(p)):
            table[os.path.realpath(p)] = 'read'
    write = ['/dev/null']
    read = ['/dev/urandom', '/proc/%d' % os.getpid()]
    # CUDA initialization renames its own threads (writes /proc/<self>/task/*/comm) and fails entirely (304) if it cannot; only this
    # process's own folder is opened
    if gpu:
        read.remove('/proc/%d' % os.getpid())
        write.append('/proc/%d' % os.getpid())
        write += [p for p in GPU_SHARED if os.path.exists(p)]
        write.append(gpu[1])
        read += [p for p in GPU_READ if os.path.exists(p)]
    rules = allowlist(table, read=read, write=write)
    os.closerange(3, resource.getrlimit(resource.RLIMIT_NOFILE)[0])
    proxy = 'http://127.0.0.1:%d' % port
    os.environ.clear()
    os.environ.update(PATH=os.path.join(dirs['pkgs'], 'bin') + ':' + os.path.join(env, 'bin') + ':/usr/bin:/bin', LANG='C.UTF-8', TMPDIR=dirs['tmp'], HOME=dirs['home'],
                      MPLCONFIGDIR=dirs['tmp'], PYTHONPATH=dirs['pkgs'], PIP_TARGET=dirs['pkgs'], PIP_CACHE_DIR=os.path.join(dirs['cache'], 'pip'),
                      PIP_DISABLE_PIP_VERSION_CHECK='1', PIP_NO_INPUT='1', XDG_CACHE_HOME=dirs['cache'], HF_HOME=os.path.join(dirs['cache'], 'huggingface'),
                      TORCH_HOME=os.path.join(dirs['cache'], 'torch'), HTTP_PROXY=proxy, HTTPS_PROXY=proxy, http_proxy=proxy, https_proxy=proxy,
                      OMP_NUM_THREADS='8', OPENBLAS_NUM_THREADS='8')
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu[0] if gpu else ""
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    cpu = int(timeout) * 24 + 30                                    # the parent handles wall time; CPU seconds assume 24 cores
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 2))
    resource.setrlimit(resource.RLIMIT_FSIZE, (10 << 30, 10 << 30))    # 10 GB per file; no RLIMIT_AS (CUDA needs large blocks of virtual address space)
    os.nice(10)
    seccomp_filter(abi(), ignore_mode_changes=True, tcp_client=True)
    restrict(rules, connect_ports=(port,))
    drop_capabilities()
    os.chdir(workspace)
    os.execve(python, [python, '-P', '-c', code], dict(os.environ))


if __name__ == '__main__':
    main()
