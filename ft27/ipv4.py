"""Optional Google Colab CLI entry point for networks with broken IPv6."""

import socket
from colab_cli.cli import main

resolve = socket.getaddrinfo


def ipv4(host, port, family=0, type=0, proto=0, flags=0):
    return resolve(host, port, socket.AF_INET if not family else family, type, proto, flags)


if __name__ == "__main__":
    socket.getaddrinfo = ipv4
    raise SystemExit(main())
