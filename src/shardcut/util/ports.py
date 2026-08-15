from __future__ import annotations

import socket


def reserve_local_port() -> int:
    """Ask the kernel for an unused loopback TCP port.

    The socket is intentionally released before torchrun starts. The rendezvous uses a
    fresh temporary directory as a second isolation boundary, so the small bind race is
    preferable to passing an inherited socket PyTorch cannot consume.
    """

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])
