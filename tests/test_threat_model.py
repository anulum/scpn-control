# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Threat model document truth.
"""Hold docs/threat_model.md to the tree it describes.

The document names the file that answers each threat. A file that is renamed
or removed without the document following would leave a rule that points at
nothing, so every path the document names must exist. The claims that can be
read from the source are read here: the package is parsed for unsafe loaders,
dynamic evaluation and shell execution, and the defaults the document states
are compared with the code.
"""

from __future__ import annotations

import ast
import re
import urllib.request
from pathlib import Path

import pytest

from scpn_control.phase.ws_phase_stream import PhaseStreamServer
from scpn_control.physics_debug import ProviderPolicy, _http_opener

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "scpn_control"
DOCUMENT = ROOT / "docs" / "threat_model.md"
SECTIONS = (
    "## 1. Scope",
    "## 2. Assets",
    "## 3. Trust boundaries and entry points",
    "## 4. Threats and the rules that answer them",
    "## 5. Residual risks",
    "## 6. Assumptions",
    "## 7. Review",
)
NAMED_PATH = re.compile(r"`([A-Za-z0-9_./-]+\.(?:py|json|yml|yaml|toml|rs|ts|tsx)|Dockerfile)`")
ROOT_PREFIXES = (
    ".github/",
    "tools/",
    "tests/",
    "dashboard/",
    "examples/",
    "scpn-control-rs/",
    "studio-web/",
    "streamlit_app.py",
    "Dockerfile",
)
UNSAFE_CALLS = frozenset(
    {
        "yaml.load",
        "yaml.load_all",
        "yaml.unsafe_load",
        "yaml.unsafe_load_all",
        "yaml.full_load",
        "yaml.full_load_all",
        "yaml.safe_load",
        "yaml.safe_load_all",
        "pickle.load",
        "pickle.loads",
        "pickle.Unpickler",
        "_pickle.load",
        "_pickle.loads",
        "_pickle.Unpickler",
        "marshal.load",
        "marshal.loads",
        "shelve.open",
        "builtins.eval",
        "builtins.exec",
        "builtins.__import__",
        "torch.jit.load",
    }
)
SHELL_CALLS = frozenset(
    {
        "os.system",
        "os.popen",
        "asyncio.create_subprocess_shell",
        "subprocess.getoutput",
        "subprocess.getstatusoutput",
    }
)
PROCESS_CALLS = frozenset(
    {
        "subprocess.run",
        "subprocess.Popen",
        "subprocess.call",
        "subprocess.check_call",
        "subprocess.check_output",
    }
)
UNSAFE_BUILTINS = frozenset({"eval", "exec", "__import__"})
SHELL_POSITION = 8


def _text() -> str:
    """Return the threat model document."""
    return DOCUMENT.read_text(encoding="utf-8")


def _resolve(name: str) -> Path:
    """Return the path a name in the document refers to."""
    if name.startswith(ROOT_PREFIXES):
        return ROOT / name
    return PACKAGE / name


def _source(relative: str) -> str:
    """Return the text of one package module."""
    return (PACKAGE / relative).read_text(encoding="utf-8")


def _is_literal(node: ast.expr | None, value: bool) -> bool:
    """Return whether a keyword value is the given boolean literal."""
    return isinstance(node, ast.Constant) and node.value is value


def _dotted(node: ast.expr) -> str | None:
    """Return ``a.b.c`` for a chain of attribute accesses on a name."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(node.id)
    return ".".join(reversed(parts))


def _aliases(tree: ast.AST) -> dict[str, str]:
    """Map each imported local name to the dotted name it stands for."""
    names: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                local = alias.asname or alias.name.split(".")[0]
                names[local] = alias.name if alias.asname else alias.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            for alias in node.names:
                names[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    return names


def _resolved(func: ast.expr, names: dict[str, str]) -> str | None:
    """Return the dotted name a call target stands for, after import aliases."""
    dotted = _dotted(func)
    if dotted is None:
        return None
    head, _, rest = dotted.partition(".")
    full = names.get(head, head)
    return f"{full}.{rest}" if rest else full


def _dangerous_calls(source: str, label: str) -> tuple[list[str], list[str]]:
    """Return the unsafe-loader and the shell-execution calls of one module.

    The module is parsed, so a string or a comment that merely mentions a name
    is never a call, and a call cannot hide behind spacing, an alias, a
    ``from`` import or a chain of attributes.
    """
    tree = ast.parse(source, filename=label)
    names = _aliases(tree)
    unsafe: list[str] = []
    shell: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        target = _resolved(node.func, names)
        if target is None:
            continue
        where = f"{label}:{node.lineno}"
        keywords = {kw.arg: kw.value for kw in node.keywords if kw.arg is not None}
        unpacked = any(kw.arg is None for kw in node.keywords)
        if target in UNSAFE_BUILTINS or target in UNSAFE_CALLS:
            unsafe.append(f"{where}:{target}")
        if target in SHELL_CALLS:
            shell.append(f"{where}:{target}")
        if re.fullmatch(r"numpy(\.\w+)*\.load", target) and not _is_literal(keywords.get("allow_pickle"), False):
            unsafe.append(f"{where}:{target} may unpickle")
        if target == "torch.load" and not _is_literal(keywords.get("weights_only"), True):
            unsafe.append(f"{where}:torch.load may unpickle")
        if target in PROCESS_CALLS:
            if node.args and isinstance(node.args[0], ast.Constant | ast.JoinedStr):
                shell.append(f"{where}:command given as one string")
            if unpacked or any(isinstance(arg, ast.Starred) for arg in node.args):
                shell.append(f"{where}:arguments unpacked, shell cannot be read")
            if len(node.args) > SHELL_POSITION:
                shell.append(f"{where}:shell given by position")
        if "shell" in keywords and not _is_literal(keywords["shell"], False):
            shell.append(f"{where}:shell keyword is not False")
    return unsafe, shell


def _package_scan() -> tuple[list[str], list[str]]:
    """Scan every module of the package."""
    unsafe: list[str] = []
    shell: list[str] = []
    for path in sorted(PACKAGE.rglob("*.py")):
        found = _dangerous_calls(path.read_text(encoding="utf-8"), path.relative_to(ROOT).as_posix())
        unsafe.extend(found[0])
        shell.extend(found[1])
    return unsafe, shell


def test_the_document_has_its_sections_in_order() -> None:
    """The seven sections appear once each, in order."""
    text = _text()
    positions = [text.index(section) for section in SECTIONS]
    assert positions == sorted(positions)


def test_every_named_file_exists() -> None:
    """Every file the document names exists in the tree."""
    names = sorted(set(NAMED_PATH.findall(_text())))
    assert len(names) >= 40
    assert any(name.endswith(".rs") for name in names)
    assert any(name.endswith(".ts") for name in names)
    assert "Dockerfile" in names
    missing = [name for name in names if not _resolve(name).is_file()]
    assert missing == []


def test_every_threat_has_an_identifier_a_rule_and_a_place() -> None:
    """Threat rows are numbered without gaps and each names a file."""
    rows = re.findall(r"^\| (T-\d+) \| (.+?) \| (.+?) \| (.+?) \|$", _text(), re.M)
    identifiers = [row[0] for row in rows]
    assert identifiers == [f"T-{number}" for number in range(1, len(rows) + 1)]
    assert len(rows) >= 15
    for _, threat, rule, place in rows:
        assert threat.strip() and rule.strip()
        assert NAMED_PATH.search(place), place


def test_the_package_has_no_unsafe_loader_or_dynamic_evaluation() -> None:
    """T-1 claims no eval, exec, pickle, marshal or YAML load, and safe NumPy and model loads."""
    assert _package_scan()[0] == []


def test_no_command_is_started_through_a_shell() -> None:
    """T-10 claims every subprocess is started from an argument list."""
    assert _package_scan()[1] == []


@pytest.mark.parametrize(
    ("source", "kind"),
    [
        ('import yaml\nx = yaml.load(raw) or fail("bad load")\n', "unsafe"),
        ("import yaml as y\nx = y.full_load(raw)\n", "unsafe"),
        ("from pickle import loads as decode\nx = decode(raw)\n", "unsafe"),
        ("import pickle\nx = pickle.Unpickler(stream).load()\n", "unsafe"),
        ("import marshal\nx = marshal.loads(raw)\n", "unsafe"),
        ('x = eval(text)  # "eval"\n', "unsafe"),
        ("exec(code)\n", "unsafe"),
        ("import numpy as np\nx = np.load(path)\n", "unsafe"),
        ("import numpy as np\nx = np.load(path, allow_pickle=flag)\n", "unsafe"),
        ("import torch\nx = torch.load(path)\n", "unsafe"),
        ("import torch\nx = torch.load(path, weights_only=False)\n", "unsafe"),
        ("import torch\nx = torch.jit.load(path)\n", "unsafe"),
        ("import numpy as np\nx = np.lib.npyio.load(path)\n", "unsafe"),
        ("import builtins\nx = builtins.eval(text)\n", "unsafe"),
        ("from builtins import eval\nx = eval(text)\n", "unsafe"),
        ("from builtins import exec as run\nrun(code)\n", "unsafe"),
        ("module = __import__(name)\n", "unsafe"),
        ("import _pickle\nx = _pickle.loads(raw)\n", "unsafe"),
        ("import shelve\ndb = shelve.open(path)\n", "unsafe"),
        ("import yaml\nx = list(yaml.safe_load_all(raw))\n", "unsafe"),
        ("import os.path\nos.system(cmd)\n", "shell"),
        ("import subprocess\nsubprocess.run(cmd, **options)\n", "shell"),
        ("import subprocess\nsubprocess.run(*arguments)\n", "shell"),
        ("import subprocess as sp\nsp.Popen(cmd, -1, None, None, None, None, None, True, True)\n", "shell"),
        ("import subprocess\nsubprocess.run(cmd, shell = True)\n", "shell"),
        ("import subprocess\nsubprocess.run(cmd, shell=flag)\n", "shell"),
        ('import subprocess\nsubprocess.run("ls -l")\n', "shell"),
        ('import subprocess\nsubprocess.check_output(f"tool {name}")\n', "shell"),
        ("import os\nos.system(cmd)\n", "shell"),
        ("from os import popen\npopen(cmd)\n", "shell"),
        ("import asyncio\nasyncio.create_subprocess_shell(cmd)\n", "shell"),
    ],
)
def test_the_scan_catches_each_dangerous_form(source: str, kind: str) -> None:
    """The parsed scan reports every dangerous form it is meant to find."""
    unsafe, shell = _dangerous_calls(source, "sample.py")
    assert (unsafe if kind == "unsafe" else shell) != []


@pytest.mark.parametrize(
    "source",
    [
        'message = "never call eval( or pickle.loads( or shell=True here"\n',
        "import numpy as np\nx = np.load(path, allow_pickle=False)\n",
        "import torch\nx = torch.load(stream, map_location='cpu', weights_only=True)\n",
        'import subprocess\nsubprocess.run(["git", "rev-parse"], shell=False)\n',
        "model.eval()\n",
        "import torch\nscripted = torch.jit.script(model)\n",
        "import importlib\nmodule = importlib.import_module(name)\n",
        'import subprocess\nsubprocess.run(["tool", *extra], timeout=5, check=True)\n',
    ],
)
def test_the_scan_accepts_safe_forms(source: str) -> None:
    """The parsed scan reports nothing for safe forms and plain mentions."""
    assert _dangerous_calls(source, "sample.py") == ([], [])


def test_stored_file_readers_are_bounded_as_the_document_says() -> None:
    """Entry points and T-2: bounded equilibrium grids and a capped archive size."""
    eqdsk = _source("core/eqdsk.py")
    assert "_MAX_GRID_DIM = " in eqdsk and "_MAX_BOUNDARY_POINTS = " in eqdsk
    assert "np.isfinite(" in eqdsk
    archive = _source("_npz.py")
    assert "_MAX_NPZ_DECOMPRESSED_BYTES = " in archive
    assert "class NpzSizeError(ValueError)" in archive
    checkpoint = _source("core/checkpoint.py")
    assert "def _validate_finite_tree(" in checkpoint
    assert "sha256" not in checkpoint
    assert "verify_artifact: bool = False" in _source("core/real_data_manifest.py")


def test_the_model_checkpoint_pin_is_optional_and_verified_first() -> None:
    """T-4 and the first residual risk: a pin is verified, and no pin is required by default."""
    loader = _source("control/disruption_checkpoint.py")
    assert "require_pin: bool = False" in loader
    assert loader.index("verified_checkpoint_snapshot(") < loader.index("torch.load(")
    assert "def verified_checkpoint_snapshot(" in _source("control/disruption_checkpoint_integrity.py")


def test_the_phase_stream_defaults_are_what_the_document_says() -> None:
    """T-5, T-6 and T-7 state the stream's defaults."""
    server = PhaseStreamServer.__dataclass_fields__
    assert server["api_key"].default is None
    assert server["require_client_auth"].default is True
    assert server["require_tls"].default is False
    assert server["allow_query_token_auth"].default is False
    assert server["allow_insecure_remote"].default is False
    assert server["allowed_origins"].default == ()
    for limit in ("max_payload_bytes", "command_rate_limit", "max_clients"):
        default = server[limit].default
        assert isinstance(default, int) and default > 0, limit
    stream = _source("phase/ws_phase_stream.py")
    assert "hmac.compare_digest(candidate, self.api_key)" in stream
    assert "_MIN_API_KEY_BYTES = 16" in stream
    assert 'async def serve(self, host: str = "127.0.0.1"' in stream
    assert "api_key is required unless require_client_auth is disabled" in stream
    assert "api_key is required when binding the phase stream outside loopback" in stream
    assert "ssl_context is required for non-loopback binds unless allow_insecure_remote is enabled" in stream
    assert '@click.option("--host", default="127.0.0.1", help="Bind address")' in _source("cli.py")


def test_the_debugger_reaches_loopback_only_by_default() -> None:
    """T-8 states the provider policy and the opener's handlers."""
    policy = ProviderPolicy()
    assert policy.allow_remote_providers is False
    assert all(prefix.split("://", 1)[1] in {"127.0.0.1", "localhost"} for prefix in policy.allowed_endpoint_prefixes)
    handlers = vars(_http_opener(policy))["handlers"]
    assert isinstance(handlers, list) and handlers
    refused = (urllib.request.FileHandler, urllib.request.FTPHandler, urllib.request.DataHandler)
    assert not any(isinstance(handler, refused) for handler in handlers)
    debugger = _source("physics_debug.py")
    assert "redirected.headers = {}" in debugger


def test_the_native_solver_policy_is_what_the_document_says() -> None:
    """T-9 and the residual risks state the library path and source checks."""
    bridge = _source("core/hpc_bridge.py")
    assert '_ALLOW_EXTERNAL_SOLVER_LIB = "SCPN_ALLOW_EXTERNAL_SOLVER_LIB"' in bridge
    assert "solver library path must be absolute" in bridge
    assert 'if os.environ.get(_ALLOW_EXTERNAL_SOLVER_LIB) != "1":' in bridge
    assert "def _verify_solver_source(" in bridge
    assert bridge.count("_verify_solver_source(") >= 2
    assert (PACKAGE / "core" / "solver_manifest.json").is_file()


def test_the_container_and_the_dashboards_are_as_disclosed() -> None:
    """The residual risks: no unprivileged user, no port, example dashboards."""
    image = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "\nUSER " not in image
    assert "\nEXPOSE " not in image
    assert 'CMD ["info"]' in image
    assert "streamlit" in (ROOT / "dashboard" / "control_dashboard.py").read_text(encoding="utf-8")
    assert "streamlit" in (ROOT / "streamlit_app.py").read_text(encoding="utf-8").lower()


def test_every_process_start_is_named_in_the_document() -> None:
    """T-10 names every module that starts a process."""
    starters = []
    for path in sorted(PACKAGE.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names = _aliases(tree)
        if any(isinstance(node, ast.Call) and _resolved(node.func, names) in PROCESS_CALLS for node in ast.walk(tree)):
            starters.append(path.relative_to(PACKAGE).as_posix())
    row = next(line for line in _text().splitlines() if line.startswith("| T-10 |"))
    assert sorted(NAMED_PATH.findall(row)) == starters
    assert len(starters) == 7


def test_no_workflow_builds_or_publishes_a_container_image() -> None:
    """Assets and T-12 say no image is published."""
    for workflow in sorted((ROOT / ".github" / "workflows").glob("*.yml")):
        text = workflow.read_text(encoding="utf-8").lower()
        for marker in ("docker build", "docker push", "build-push-action", "ghcr.io", "docker/login-action"):
            assert marker not in text, (workflow.name, marker)
    publish = (ROOT / ".github" / "workflows" / "publish-pypi.yml").read_text(encoding="utf-8")
    release = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "attest-build-provenance@" in publish and "subject-path: dist/*" in publish
    assert "pypa/gh-action-pypi-publish@" in publish and "id-token: write" in publish
    assert "attest-build-provenance@" in release
    for subject in ("dist/*.tar.gz", "sbom.json", "SHA256SUMS.txt"):
        assert subject in release, subject


def test_the_transport_bridge_is_what_the_document_says() -> None:
    """Entry points, T-15 and the residual risks state the UDP bridge's behaviour."""
    bridge = (ROOT / "scpn-control-rs/crates/control-python/src/transport_bridge.rs").read_text(encoding="utf-8")
    for line in (
        'const DEFAULT_ENDPOINT: &str = "239.0.0.1";',
        "const DEFAULT_HEARTBEAT_PORT: u16 = 0;",
        "const HEARTBEAT_MIN_KEY_BYTES: usize = 32;",
        "const HEARTBEAT_MAX_KEY_BYTES: usize = 64;",
        'const HEARTBEAT_KEY_FILE_ENV: &str = "SCPN_CONTROL_HEARTBEAT_KEY_FILE";',
        'const HEARTBEAT_ALLOWED_SOURCE_ENV: &str = "SCPN_CONTROL_HEARTBEAT_ALLOWED_SOURCE";',
        'const HEARTBEAT_BIND_HOST_ENV: &str = "SCPN_CONTROL_HEARTBEAT_BIND_HOST";',
        'const DEFAULT_HEARTBEAT_BIND_HOST: &str = "127.0.0.1";',
        "type HmacSha256 = Hmac<Sha256>;",
        "if source != auth.allowed_source",
        "|| frame.len() != HEARTBEAT_FRAME_BYTES",
        "if counter <= *last_counter {",
        "metadata.file_type().is_symlink() || !metadata.is_file()",
        "metadata.permissions().mode() & 0o077 != 0",
    ):
        assert line in bridge, line
    extension = (ROOT / "scpn-control-rs/crates/control-python/src/lib.rs").read_text(encoding="utf-8")
    assert "m.add_class::<PyUdpTransportBridge>()?;" in extension


def test_the_rust_readers_and_their_fuzz_targets_exist() -> None:
    """Entry points and the residual risks state the Rust readers."""
    config = (ROOT / "scpn-control-rs/crates/control-types/src/config.rs").read_text(encoding="utf-8")
    assert "pub fn from_file<P: AsRef<Path>>(path: P) -> FusionResult<Self> {" in config
    assert "file.read_to_string(&mut contents)?;" in config
    assert "fn deserialize_grid_resolution" in config
    core = ROOT / "scpn-control-rs/crates/control-core/src"
    assert "pub fn import_vmec_like_text(" in (core / "vmec_interface.rs").read_text(encoding="utf-8")
    assert "pub fn parse_bout_stability(" in (core / "bout_interface.rs").read_text(encoding="utf-8")
    targets = ROOT / "scpn-control-rs/fuzz/fuzz_targets"
    for target in ("config_json.rs", "vmec_import.rs", "bout_stability.rs"):
        assert (targets / target).is_file(), target


def test_the_studio_remote_sends_only_the_two_documented_requests() -> None:
    """Entry points say the remote asks the session endpoint and reads a feed."""
    requests = {}
    for path in sorted((ROOT / "studio-web" / "src").rglob("*.ts*")):
        text = path.read_text(encoding="utf-8")
        found = re.findall(r"\bfetch\((.+)\)", text)
        if found and ".test." not in path.name:
            requests[path.relative_to(ROOT).as_posix()] = found
        for other in ("XMLHttpRequest", "new WebSocket(", "sendBeacon(", "EventSource("):
            assert other not in text, (path.name, other)
    assert sorted(requests) == ["studio-web/src/auth.ts", "studio-web/src/feed.ts"]
    assert requests["studio-web/src/auth.ts"] == ["url, { credentials: 'include', signal: controller.signal }"]
    assert requests["studio-web/src/feed.ts"] == ["url, { signal: controller.signal }"]
    assert "DEFAULT_AUTH_URL = '/api/v1/auth/me'" in (ROOT / "studio-web/src/auth.ts").read_text(encoding="utf-8")


def test_the_remaining_switches_and_readers_are_as_stated() -> None:
    """T-9, the residual risks and the evidence readers."""
    bridge = _source("core/hpc_bridge.py")
    assert 'if os.environ.get("SCPN_ALLOW_NATIVE_BUILD") != "1":' in bridge
    assert 'if source == "SCPN_SOLVER_LIB" and not any(' in bridge
    assert "require_client_auth=False" in (ROOT / "examples" / "streamlit_ws_client.py").read_text(encoding="utf-8")
    assert 'envvar="SCPN_PHASE_WS_API_KEY"' in _source("cli.py")
    for reader in (
        "benchmark_record_integrity.py",
        "core/ida_same_case_evidence.py",
        "scpn/runtime_safety_certificate.py",
        "reactor_semantic_admission/admission.py",
    ):
        assert "sha256" in _source(reader), reader
    assert "No facility endpoint, credential, or physical default is" in _source("core/imas_adapter.py")


def test_the_document_is_linked_from_the_policy_and_the_site() -> None:
    """The policy, the navigation and Security Insights point to the document."""
    security = (ROOT / "SECURITY.md").read_text(encoding="utf-8")
    navigation = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    insights = (ROOT / "SECURITY-INSIGHTS.yml").read_text(encoding="utf-8")
    assert "(docs/threat_model.md)" in security
    assert "Threat Model: threat_model.md" in navigation
    assert "docs/threat_model.md" in insights
