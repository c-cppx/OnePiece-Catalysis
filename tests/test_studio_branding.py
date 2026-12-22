from __future__ import annotations

from onepiece_studio.branding import (
    activate_tk_window,
    apply_tk_application_identity,
    centered_window_geometry,
    load_studio_icon_image,
    studio_icon_path,
)


def test_splash_geometry_is_centered_and_smaller_than_display() -> None:
    assert centered_window_geometry(1920, 1080) == "520x280+700+400"
    assert centered_window_geometry(480, 320) == "400x240+40+40"


def test_studio_icon_is_packaged_square_png() -> None:
    path = studio_icon_path()
    assert path.is_file()
    assert path.suffix == ".png"

    icon = load_studio_icon_image()
    assert icon.size == (512, 512)
    assert icon.mode == "RGBA"


def test_tk_application_identity_uses_onepiece_name() -> None:
    calls: list[object] = []

    class Tcl:
        def call(self, *arguments):
            calls.append(arguments)

    class Root:
        tk = Tcl()

        def title(self, value):
            calls.append(("title", value))

    apply_tk_application_identity(Root())

    assert calls == [
        ("title", "OnePiece"),
        ("tk", "appname", "OnePiece"),
    ]


def test_startup_activation_brings_window_forward_then_releases_topmost() -> None:
    calls: list[object] = []

    class Root:
        def after_idle(self, callback):
            calls.append("after_idle")
            callback()

        def deiconify(self):
            calls.append("deiconify")

        def lift(self):
            calls.append("lift")

        def attributes(self, name, value):
            calls.append((name, value))

        def focus_force(self):
            calls.append("focus_force")

        def after(self, milliseconds, callback):
            calls.append(("after", milliseconds))
            callback()

    activate_tk_window(Root(), topmost_ms=275)

    assert calls == [
        "after_idle",
        "deiconify",
        "lift",
        ("-topmost", True),
        "focus_force",
        ("after", 275),
        ("-topmost", False),
    ]
