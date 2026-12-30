# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Streamlit stream client tests

"""The Streamlit client reaches a stream server that asks for a key.

The page of the client runs in a process of its own against a real server on the
loopback address. The page connects before the server listens, as a reader does
who starts both at once.

Streamlit and websockets are optional. Without them the tests hold the refusals
of the server and of the client, and nothing else: whether the key arrives is
only tested where both are installed.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import random
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from scpn_control.cli import main
from scpn_control.phase.realtime_monitor import RealtimeMonitor
from scpn_control.phase.ws_phase_stream import PhaseStreamServer

ROOT = Path(__file__).resolve().parents[1]
CLIENT = ROOT / "examples/streamlit_ws_client.py"
KEY_VARIABLE = "SCPN_PHASE_WS_API_KEY"
KEY = "a-key-for-this-test-only"

#: Seconds after which a process or a server that hangs ends the test.
HANGS_AFTER_S = 300.0


def _server() -> PhaseStreamServer:
    """Return a small stream server that asks for the key."""
    monitor = RealtimeMonitor.from_paper27(L=4, N_per=10, zeta_uniform=0.5, psi_driver=0.0)
    return PhaseStreamServer(monitor=monitor, tick_interval_s=0.01, api_key=KEY)


def _environment(key: str | None) -> dict[str, str]:
    """Return this environment with the given key and no other."""
    environment = {name: value for name, value in os.environ.items() if name != KEY_VARIABLE}
    return environment if key is None else {**environment, KEY_VARIABLE: key}


def _free_port() -> int:
    """Return a port of the loopback address that nothing listens on.

    The server takes it some seconds later, when the page is ready. Systems hand
    the ports from 32768 upwards to outgoing connections, so this one lies below.
    """
    for port in random.sample(range(20000, 32768), 100):
        with contextlib.suppress(OSError), socket.socket() as probe:
            probe.bind(("127.0.0.1", port))
            return port
    pytest.fail("none of 100 ports is free")


def _visit(server: PhaseStreamServer, key: str | None, typed: str) -> dict[str, Any]:
    """Use the page against the server; ``typed`` is the address in the page."""
    port = _free_port()
    command = [sys.executable, str(ROOT / "tests/streamlit_client_page.py"), typed.format(port=port)]
    stream = threading.Thread(target=server.serve_sync, kwargs={"port": port}, daemon=True)
    with subprocess.Popen(
        [*command, "--ws-url", f"ws://127.0.0.1:{port}"],
        env=_environment(key),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    ) as page:
        assert page.stdout is not None and page.stderr is not None
        try:
            assert page.stdout.readline() == "connected\n", page.stderr.read()
            stream.start()
            deadline = time.monotonic() + HANGS_AFTER_S
            counted = server.runtime_counters()
            while not (counted["auth_successes"] or counted["authentication_failures"]):
                assert stream.is_alive(), "the server ended before the page reached it"
                assert time.monotonic() < deadline, "the page never reached the server"
                time.sleep(0.05)
                counted = server.runtime_counters()
            verdict = "admitted\n" if counted["auth_successes"] else "refused\n"
            output, errors = page.communicate(verdict, timeout=HANGS_AFTER_S)
        finally:
            page.kill()
            server.stop()
    stream.join(HANGS_AFTER_S)
    assert (page.returncode, stream.is_alive()) == (0, False), errors
    assert KEY not in output + errors
    shown = json.loads(output)
    assert shown["exceptions"] == []
    return dict(shown)


def _packages_refused() -> bool:
    """Hold the refusals without the optional packages; ``False`` when both are there."""
    if importlib.util.find_spec("websockets") is None:
        with pytest.raises(ImportError, match="^pip install websockets$"):
            _server().serve_sync(port=_free_port())
        return True
    if importlib.util.find_spec("streamlit") is None:
        client = subprocess.run([sys.executable, str(CLIENT)], capture_output=True, text=True, timeout=HANGS_AFTER_S)
        assert (client.returncode, client.stderr) == (1, "pip install streamlit\n")
        return True
    return False


def test_the_client_sends_the_key_of_its_environment_to_the_address_of_the_operator() -> None:
    """The stream arrives, a command takes effect and the page never shows the key."""
    if _packages_refused():
        return
    server = _server()
    shown = _visit(server, KEY, "ws://127.0.0.1:{port}")
    assert shown["frames"] > 0
    assert shown["errors"] == []
    assert shown["notes"] == []
    assert server.monitor.psi_driver == 1.5
    assert server.runtime_counters()["authentication_failures"] == 0


@pytest.mark.parametrize(
    ("key", "typed", "note"),
    [
        (KEY, "ws://localhost:{port}", "The key is sent only to the address given with --ws-url."),
        (None, "ws://127.0.0.1:{port}", f"{KEY_VARIABLE} is not set: a server with a key refuses this client."),
    ],
)
def test_a_page_that_sends_no_key_is_refused_and_says_why(key: str | None, typed: str, note: str) -> None:
    """The key goes to no other address, a missing key is named and a failed command shows no foreign text."""
    if _packages_refused():
        return
    server = _server()
    shown = _visit(server, key, typed)
    assert shown["frames"] == 0
    assert shown["errors"] == ["The server did not take the command. The log of this page names the reason."] * 2
    assert shown["notes"] == [note]
    assert server.monitor.psi_driver == 0.0
    assert server.runtime_counters()["auth_successes"] == 0


def test_the_server_command_reads_the_variable_that_the_client_reads() -> None:
    """One variable serves both, so that no command has to carry the key."""
    option = next(option for option in main.commands["live"].params if option.name == "api_key")
    assert option.envvar == KEY_VARIABLE
    assert f'os.environ.get("{KEY_VARIABLE}")' in CLIENT.read_text(encoding="utf-8")
