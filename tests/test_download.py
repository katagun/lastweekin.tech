"""The network policy and transport, with no external connections."""

import gzip
import socket
from io import BytesIO
from threading import Event
from time import monotonic

import pytest

from lastweekintech import download


def dns_record(ip, port=443):
    return (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (ip, port))


def test_resolves_each_redirect_before_opening_a_connection(monkeypatch):
    checked = []
    requests = []

    def resolve(host, port, **kwargs):
        checked.append(host)
        address = "93.184.216.34" if host == "public.example" else "127.0.0.1"
        return [dns_record(address, port)]

    def request(address, host, *args):
        requests.append((address, host))
        return download._Response(302, "https://other.example/article")

    monkeypatch.setattr(download.socket, "getaddrinfo", resolve)
    monkeypatch.setattr(download, "_request_address", request)
    with pytest.raises(ValueError, match="public IP addresses"):
        download.fetch_public("https://public.example/news", user_agent="Test", timeout=2)
    assert checked == ["public.example", "other.example"]
    assert requests == [("93.184.216.34", "public.example")]


def test_rejects_a_dns_answer_with_a_mix_of_public_and_nonpublic_ips(monkeypatch):
    monkeypatch.setattr(
        download.socket,
        "getaddrinfo",
        lambda *args, **kwargs: [dns_record("93.184.216.34"), dns_record("192.168.1.1")],
    )
    with pytest.raises(ValueError, match="public IP addresses"):
        download._resolve_public("mixed.example", 443, monotonic() + 2)


def test_bounded_relative_redirects_use_the_same_deadline(monkeypatch):
    seen = []

    def request(host, port, tls, target, user_agent, deadline):
        seen.append((host, target, deadline))
        return download._Response(302, "/pending")

    monkeypatch.setattr(download, "_request", request)
    with pytest.raises(OSError, match="redirect limit"):
        download.fetch_public("https://example.test/start", user_agent="Test", timeout=1)
    assert len(seen) == 6
    assert {host for host, _, _ in seen} == {"example.test"}
    assert {target for _, target, _ in seen} == {"/start", "/pending"}
    assert len({deadline for _, _, deadline in seen}) == 1


def test_dns_wait_cannot_extend_the_deadline(monkeypatch):
    release = Event()

    def resolve(*args, **kwargs):
        release.wait(2)
        return [dns_record("93.184.216.34")]

    monkeypatch.setattr(download.socket, "getaddrinfo", resolve)
    try:
        with pytest.raises(TimeoutError, match="DNS lookup deadline"):
            download._resolve_public("slow.example", 443, monotonic() + 0.05)
        assert not release.is_set()
    finally:
        release.set()


class FakeResponse(BytesIO):
    status = 200

    def __init__(self, body, headers=None):
        super().__init__(body)
        self.headers = headers or {}

    def getheader(self, name, default=None):
        return self.headers.get(name, default)


@pytest.fixture
def transport(monkeypatch):
    state = {}
    interrupted = Event()

    class FakeSocket:
        def settimeout(self, timeout):
            state["timeout"] = timeout

        def connect(self, destination):
            state["destination"] = destination

        def do_handshake(self):
            state["handshake"] = True

        def shutdown(self, how):
            interrupted.set()

        def close(self):
            pass

    class FakeConnection:
        def __init__(self, host, port, **kwargs):
            state["host"] = (host, port)

        def request(self, method, target, headers):
            state["request"] = (method, target, headers)

        def getresponse(self):
            return state["response"]

        def close(self):
            pass

    def wrap(sock, *, server_hostname, do_handshake_on_connect):
        state["server_hostname"] = server_hostname
        return sock

    monkeypatch.setattr(download.socket, "socket", lambda *_: FakeSocket())
    monkeypatch.setattr(download.http.client, "HTTPConnection", FakeConnection)
    monkeypatch.setattr(download._TLS, "wrap_socket", wrap)
    return state, interrupted


def test_pins_the_connection_to_the_checked_ip_and_keeps_the_tls_host(transport):
    state, _ = transport
    state["response"] = FakeResponse(b"Article body")
    response = download._request_address(
        "93.184.216.34", "example.test", 443, True, "/article", "Test", monotonic() + 1
    )
    assert response.body == b"Article body"
    assert state["destination"] == ("93.184.216.34", 443)
    assert state["host"] == ("example.test", 443)
    assert state["server_hostname"] == "example.test"
    assert state["handshake"] is True


@pytest.mark.parametrize("encoding", ["identity", "gzip"])
def test_counts_decoded_bytes_against_the_response_limit(monkeypatch, transport, encoding):
    state, _ = transport
    monkeypatch.setattr(download, "_MAX_BODY_BYTES", 32)
    body = b"x" * 33
    state["response"] = FakeResponse(
        gzip.compress(body) if encoding == "gzip" else body, {"Content-Encoding": encoding}
    )
    with pytest.raises(ValueError, match="download size limit"):
        download._request_address(
            "93.184.216.34", "example.test", 443, True, "/article", "Test", monotonic() + 1
        )


def test_watchdog_interrupts_the_transport_when_the_deadline_expires(transport):
    state, interrupted = transport

    class WaitingResponse(FakeResponse):
        def read(self, *args):
            assert interrupted.wait(1), "download deadline did not shut down the socket"
            return b""

    state["response"] = WaitingResponse(b"")
    with pytest.raises(TimeoutError, match="download deadline exceeded"):
        download._request_address(
            "93.184.216.34", "example.test", 443, True, "/article", "Test", monotonic() + 0.05
        )
