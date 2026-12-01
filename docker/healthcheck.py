"""Report readiness only after the container's HTTP server responds."""
from urllib.request import ProxyHandler, build_opener


with build_opener(ProxyHandler({})).open("http://127.0.0.1:8765/", timeout=2) as response:
    if response.status != 200:
        raise SystemExit(1)
