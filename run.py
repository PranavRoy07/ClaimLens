"""One-command launcher for ClaimLens (accessible on laptop and mobile over local Wi-Fi)."""
from __future__ import annotations

import os
import socket
import uvicorn


def _get_lan_ip() -> str:
    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
            ip = info[4][0]
            if not ip.startswith("127."):
                return ip
        return socket.gethostbyname(hostname)
    except Exception:
        return "127.0.0.1"


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    lan_ip = _get_lan_ip()
    print(f"ClaimLens Local (Laptop): 127.0.0.1:{port}")
    print(f"ClaimLens Mobile (Wi-Fi): {lan_ip}:{port}")
    uvicorn.run("src.api.app:app", host="0.0.0.0", port=port, reload=True)
