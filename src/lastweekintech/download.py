"""Fetch public feed and article data through a bounded, direct connection."""

import gzip
import http.client
import ipaddress
import socket
import ssl
from dataclasses import dataclass
from queue import Empty, Queue
from threading import BoundedSemaphore, Lock, Thread, Timer
from time import monotonic
from urllib.parse import quote, urljoin, urlsplit

from lastweekintech.text import article_url

_MAX_REDIRECTS = 5
_MAX_BODY_BYTES = 5 * 1024 * 1024
_REDIRECTS = {301, 302, 303, 307, 308}
_DNS_SLOTS = BoundedSemaphore(8)
_TLS = ssl.create_default_context()


@dataclass(frozen=True)
class Download:
    url: str
    body: bytes
    content_type: str = ""


@dataclass(frozen=True)
class _Response:
    status: int
    location: str | None
    body: bytes = b""
    content_type: str = ""


def fetch_public(url: str, *, user_agent: str, timeout: float) -> Download:
    """Fetch a bounded body and independently validate each redirect destination."""
    deadline = monotonic() + timeout
    for hop in range(_MAX_REDIRECTS + 1):
        url = article_url(url)
        if not url:
            raise ValueError("expected an absolute HTTP(S) destination")
        parts = urlsplit(url)
        assert parts.hostname is not None
        host = parts.hostname.encode("idna").decode("ascii")
        tls = parts.scheme == "https"
        port = parts.port or (443 if tls else 80)
        target = quote(parts.path or "/", safe="/%:@!$&'()*+,;=~")
        if parts.query:
            target += "?" + quote(parts.query, safe="/%?:@!$&'()*+,;=~")
        response = _request(host, port, tls, target, user_agent, deadline)
        if response.status not in _REDIRECTS:
            if not 200 <= response.status < 300:
                raise OSError(f"HTTP {response.status}")
            return Download(url, response.body, response.content_type)
        if hop == _MAX_REDIRECTS or not response.location:
            raise OSError("missing redirect location or redirect limit exceeded")
        url = urljoin(url, response.location)
    raise AssertionError("redirect loop exited without a result")


def _remaining(deadline: float) -> float:
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise TimeoutError("download deadline exceeded")
    return remaining


def _resolve_public(host: str, port: int, deadline: float) -> list[str]:
    # getaddrinfo is synchronous and can outlive the deadline. Limit the
    # outstanding lookups and let timed-out callers continue independently.
    if not _DNS_SLOTS.acquire(timeout=_remaining(deadline)):
        raise TimeoutError("DNS lookup deadline exceeded")
    result: Queue[list[str] | OSError] = Queue(maxsize=1)

    def resolve() -> None:
        try:
            entries = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
            result.put(list(dict.fromkeys(str(entry[4][0]) for entry in entries)))
        except OSError as exc:
            result.put(exc)
        finally:
            _DNS_SLOTS.release()

    Thread(target=resolve, daemon=True).start()
    try:
        addresses = result.get(timeout=_remaining(deadline))
    except Empty as exc:
        raise TimeoutError("DNS lookup deadline exceeded") from exc
    if isinstance(addresses, OSError):
        raise addresses
    if not addresses or not all(_is_public(address) for address in addresses):
        raise ValueError("destination must resolve only to public IP addresses")
    return addresses


def _is_public(address: str) -> bool:
    ip = ipaddress.ip_address(address)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if isinstance(ip, ipaddress.IPv6Address) and ip.is_site_local:
        return False
    return ip.is_global and not ip.is_multicast and not ip.is_reserved


def _request(
    host: str, port: int, tls: bool, target: str, user_agent: str, deadline: float
) -> _Response:
    addresses = _resolve_public(host, port, deadline)
    for index, address in enumerate(addresses):
        try:
            return _request_address(address, host, port, tls, target, user_agent, deadline)
        except OSError:
            if index == len(addresses) - 1:
                raise
    raise AssertionError("validated address list is empty")


def _request_address(
    address: str, host: str, port: int, tls: bool, target: str, user_agent: str, deadline: float
) -> _Response:
    # Connect to a checked address without resolving the hostname again. HTTP
    # Host, TLS SNI and certificate verification still use the original host.
    timeout = _remaining(deadline)
    connection = http.client.HTTPConnection(host, port, timeout=timeout)
    family = socket.AF_INET6 if ":" in address else socket.AF_INET
    sock = socket.socket(family, socket.SOCK_STREAM)
    active = sock
    guard = Lock()

    def interrupt() -> None:
        # Keep a socket reference even if http.client transfers ownership to
        # the response on Connection: close. shutdown also interrupts reads.
        with guard:
            try:
                active.shutdown(socket.SHUT_RDWR)
            except OSError:
                active.close()

    timer = Timer(timeout, interrupt)
    timer.daemon = True
    timer.start()
    try:
        sock.settimeout(_remaining(deadline))
        sock.connect((address, port))
        if tls:
            with guard:
                active = _TLS.wrap_socket(sock, server_hostname=host, do_handshake_on_connect=False)
            active.do_handshake()
        connection.sock = active
        connection.request(
            "GET", target, headers={"User-Agent": user_agent, "Accept-Encoding": "identity"}
        )
        with connection.getresponse() as response:
            if not 200 <= response.status < 300:
                return _Response(response.status, response.getheader("Location"))
            encoding = response.getheader("Content-Encoding", "identity").lower().strip()
            if encoding == "gzip":
                with gzip.GzipFile(fileobj=response) as decompressed:
                    body = decompressed.read(_MAX_BODY_BYTES + 1)
            elif encoding in {"", "identity"}:
                body = response.read(_MAX_BODY_BYTES + 1)
            else:
                raise ValueError("unsupported response encoding")
            _remaining(deadline)
            if len(body) > _MAX_BODY_BYTES:
                raise ValueError("response exceeds the download size limit")
            return _Response(response.status, None, body, response.getheader("Content-Type", ""))
    finally:
        timer.cancel()
        connection.close()
        active.close()
