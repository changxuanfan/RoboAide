"""The egress filtering proxy of run_code's networked tier. One separate process per episode; it uses only the standard library and landlock.py
in the same folder, and imports no simulation or other repository code.

    /usr/bin/python3 -I egress_proxy.py --port P --log <episode folder>/egress.jsonl [--deny-addr A ...]

- Listens on 127.0.0.1:P. Supports CONNECT (destination port 443 only) and plain http with an absolute URI (port 80 only).
- The proxy resolves host names itself; every resolved address must be public (is_global of ipaddress) and not in --deny-addr (this machine's
  interface addresses), or the request is refused. That refuses loopback, link-local 169.254/16 (the cloud metadata service), private networks
  10/8 172.16/12 192.168/16, 100.64/10, fc00::/7, fe80::/10, multicast, reserved ranges and IPv6 addresses mapped onto them. It connects to the
  IP it checked and never resolves again (against DNS rebinding).
- Every connection gets one JSON line (time, method, destination host, port, IP connected, allowed or not, reason, bytes up and down). Only
  these, never content. This is the basis of the network audit.
- Once up it locks itself into Landlock: files may be written only in the log's folder, reads are limited to the interpreter, system libraries
  and the /etc files name resolution needs; TCP may only bind port P and connect to 80 / 443 / 53.
"""
import ipaddress
import json
import os
import select
import socket
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ALLOWED = {"CONNECT": (443,), "http": (80,)}
MAX_CONN = 64
IDLE_S = 120.0
HEADER_LIMIT = 65536


class Proxy:
    def __init__(self, port, log, deny):
        self.port, self.deny = int(port), {ipaddress.ip_address(a) for a in deny}
        self.log = open(log, "a", buffering=1)
        self.lock = threading.Lock()
        self.slots = threading.BoundedSemaphore(MAX_CONN)

    def record(self, **row):
        row["t"] = round(time.time(), 3)
        with self.lock:
            self.log.write(json.dumps(row, ensure_ascii=False) + "\n")

    def vet(self, host, port):
        """Returns (IP string to connect to, None) or (None, reason for refusal)."""
        try:
            infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except OSError as e:
            return None, f"resolution failed: {e.__class__.__name__}"
        addrs = []
        for info in infos:
            ip = ipaddress.ip_address(info[4][0].split("%")[0])
            mapped = getattr(ip, "ipv4_mapped", None)
            for a in (ip, mapped):
                if a is None:
                    continue
                if not a.is_global or a in self.deny:
                    return None, f"destination address {a} is not public (loopback, link-local, private, this machine, or reserved)"
            addrs.append(str(ip))
        v4 = [a for a in addrs if ":" not in a]
        return (v4 or addrs or [None])[0], None if (v4 or addrs) else "no address"

    def serve(self, watch_parent=False):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", self.port))
        srv.listen(64)
        sys.stdout.write("ready\n")
        sys.stdout.flush()
        while True:
            if watch_parent and sys.stdin in select.select([srv, sys.stdin], [], [])[0]:
                # Only the simulator holds the writing end. EOF on crash or
                # cancellation releases the listener even without stop().
                srv.close()
                self.log.close()
                return
            c, _ = srv.accept()
            if not self.slots.acquire(blocking=False):
                c.close()
                continue
            threading.Thread(target=self.handle, args=(c,), daemon=True).start()

    def handle(self, c):
        up = down = 0
        row = dict(method=None, host=None, port=None, ip=None, allowed=False, reason="")
        try:
            c.settimeout(30)
            buf = b""
            while b"\r\n\r\n" not in buf:
                chunk = c.recv(4096)
                if not chunk:
                    return
                buf += chunk
                if len(buf) > HEADER_LIMIT:
                    row["reason"] = "request header too long"
                    return
            head, rest = buf.split(b"\r\n\r\n", 1)
            lines = head.decode("latin-1").split("\r\n")
            parts = lines[0].split(" ")
            if len(parts) != 3:
                row["reason"] = "malformed request line"
                return
            method, target, version = parts
            row["method"] = method
            if method == "CONNECT":
                host, _, p = target.rpartition(":")
                host = host.strip("[]")
                port = int(p) if p.isdigit() else -1
                if port not in ALLOWED["CONNECT"]:
                    row.update(host=host, port=port, reason="CONNECT only to port 443")
                    c.sendall(b"HTTP/1.1 403 Forbidden\r\n\r\n")
                    return
            else:
                if not target.startswith("http://"):
                    row["reason"] = "only CONNECT or plain http with an absolute URI is accepted"
                    c.sendall(b"HTTP/1.1 400 Bad Request\r\n\r\n")
                    return
                hostport, _, path = target[len("http://"):].partition("/")
                host, _, p = hostport.rpartition(":") if ":" in hostport.split("]")[-1] else (hostport, "", "")
                host = host.strip("[]")
                port = int(p) if p.isdigit() else 80
                if port not in ALLOWED["http"]:
                    row.update(host=host, port=port, reason="plain http only to port 80")
                    c.sendall(b"HTTP/1.1 403 Forbidden\r\n\r\n")
                    return
            row.update(host=host, port=port)
            ip, why = self.vet(host, port)
            if ip is None:
                row["reason"] = why
                c.sendall(b"HTTP/1.1 403 Forbidden\r\n\r\n")
                return
            row.update(ip=ip, allowed=True)
            s = socket.create_connection((ip, port), timeout=30)
            if method == "CONNECT":
                c.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                if rest:
                    s.sendall(rest)
                    up += len(rest)
            else:
                keep = [l for l in lines[1:] if not l.lower().startswith(("proxy-", "connection:"))]
                req = (f"{method} /{path} {version}\r\n" + "\r\n".join(keep) + "\r\nConnection: close\r\n\r\n").encode("latin-1") + rest
                s.sendall(req)
                up += len(req)
            u, d = self.pipe(c, s)
            up += u
            down += d
        except (OSError, ValueError) as e:
            row["reason"] = row.get("reason") or e.__class__.__name__
        finally:
            try:
                c.close()
            except OSError:
                pass
            self.slots.release()
            self.record(**row, bytes_up=up, bytes_down=down)

    def pipe(self, a, b):
        up = down = 0
        a.settimeout(None)
        b.settimeout(None)
        socks = [a, b]
        last = time.time()
        try:
            while True:
                r, _, _ = select.select(socks, [], [], 5.0)
                if not r:
                    if time.time() - last > IDLE_S:
                        break
                    continue
                last = time.time()
                for x in r:
                    data = x.recv(65536)
                    if not data:
                        return up, down
                    (b if x is a else a).sendall(data)
                    if x is a:
                        up += len(data)
                    else:
                        down += len(data)
        finally:
            b.close()
        return up, down


def confine(log, port):
    sys.path.insert(0, HERE)
    from landlock import restrict
    read = [p for p in ("/usr", "/lib", "/lib64", "/etc/ld.so.cache", "/etc/resolv.conf", "/etc/hosts", "/etc/nsswitch.conf", "/etc/gai.conf",
                        "/etc/host.conf", "/run/systemd/resolve") if os.path.exists(p) and not os.path.islink(p)]
    rules = [(p, "read") for p in read] + [(os.path.dirname(os.path.abspath(log)), "write"), ("/dev/null", "write")]
    if os.path.islink("/etc/resolv.conf"):
        rules.append((os.path.realpath("/etc/resolv.conf"), "read"))
    restrict(rules, connect_ports=(80, 443, 53), bind_ports=(int(port),))


def main(argv):
    a = list(argv)
    port = int(a[a.index("--port") + 1])
    log = a[a.index("--log") + 1]
    deny = [a[i + 1] for i, x in enumerate(a) if x == "--deny-addr"]
    os.environ.clear()
    p = Proxy(port, log, deny)
    confine(log, port)
    p.serve(watch_parent="--watch-parent" in a)


if __name__ == "__main__":
    main(sys.argv[1:])
