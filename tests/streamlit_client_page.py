# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Operator of the stream client's page for its tests

"""Use the page of the Streamlit stream client in a process of its own.

The client reads its arguments and its key when it starts, so a test hands over
both as a shell does::

    python tests/streamlit_client_page.py ADDRESS_TYPED_INTO_THE_PAGE --ws-url ADDRESS

The process prints ``connected`` once the page tries to connect and then waits
for a line. After ``admitted`` it waits for a frame, after any other line it does
not. It disconnects, sends a reset and a value and prints what the page shows as JSON.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from streamlit.testing.v1 import AppTest

CLIENT = Path(__file__).resolve().parents[1] / "examples/streamlit_ws_client.py"

#: Seconds after which a page that never finishes ends the test.
HANGS_AFTER_S = 300.0


def press(page: AppTest, label: str) -> None:
    """Press the button with this label and run the page.

    Parameters
    ----------
    page
        Page that has run at least once.
    label
        Text on the button.
    """
    next(button for button in page.button if button.label == label).click().run()


def main() -> None:
    """Connect, disconnect, send both commands and print the page."""
    page = AppTest.from_file(str(CLIENT), default_timeout=HANGS_AFTER_S).run()
    page.text_input[0].set_value(sys.argv[1]).run()
    press(page, "Connect")
    print("connected", flush=True)
    admitted = sys.stdin.readline() == "admitted\n"
    while admitted and not page.session_state["ws_buffer"]:
        time.sleep(0.05)
    press(page, "Disconnect")
    press(page, "Send reset")
    errors = [error.value for error in page.error]
    page.slider[0].set_value(1.5)
    press(page, "Send set_psi")
    errors += [error.value for error in page.error]
    shown = {
        "frames": next(int(metric.value) for metric in page.metric if metric.label == "Frames buffered"),
        "errors": errors,
        "notes": [caption.value for caption in page.sidebar.caption],
        "exceptions": [exception.value for exception in page.exception],
        "page": repr(page.main) + repr(page.sidebar),
    }
    print(json.dumps(shown), flush=True)


if __name__ == "__main__":
    main()
