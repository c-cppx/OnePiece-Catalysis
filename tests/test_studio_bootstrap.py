from __future__ import annotations

import sys
from types import ModuleType

import onepiece_studio_bootstrap as bootstrap


def test_bootstrap_identifies_only_tk_launch_commands() -> None:
    assert bootstrap._launches_tk([])
    assert bootstrap._launches_tk(["desktop"])
    assert bootstrap._launches_tk(["workbench", "project.json"])
    assert bootstrap._launches_tk(["v2", "project.json"])
    assert not bootstrap._launches_tk(["--version"])
    assert not bootstrap._launches_tk(["qa"])
    assert not bootstrap._launches_tk(["hdf", "data.h5"])


def test_bootstrap_creates_splash_before_imported_cli_runs(monkeypatch) -> None:
    events: list[object] = []

    class Splash:
        def __init__(self) -> None:
            events.append("splash")
            self.root = object()

        def abort(self) -> None:
            events.append("abort")

    fake_cli = ModuleType("onepiece_studio.cli")

    def fake_main(argv, **kwargs):
        events.append(("cli", argv, kwargs))
        return 7

    fake_cli.main = fake_main
    monkeypatch.setattr(bootstrap, "_EarlySplash", Splash)
    monkeypatch.setitem(sys.modules, "onepiece_studio.cli", fake_cli)

    assert bootstrap.main(["workbench", "workspace.json"]) == 7
    assert events[0] == "splash"
    assert events[1][0] == "cli"
    assert events[1][1] == ["workbench", "workspace.json"]
    passed_splash = events[1][2]["startup_splash"]
    assert isinstance(passed_splash, Splash)
    assert events[1][2]["startup_root"] is passed_splash.root
