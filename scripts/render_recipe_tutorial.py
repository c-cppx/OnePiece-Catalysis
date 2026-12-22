"""Render a slow, captioned OnePiece Studio recipe tutorial as an animated GIF."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, H = 1440, 900
FPS = 2
SECONDS_PER_STEP = 5
OUT = Path(__file__).resolve().parents[1] / "artifacts/tutorials/onepiece_recipe_tutorial.gif"


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    names = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


STEPS = (
    ("Click the source node. Its variables and complete DataFrame appear immediately.", (490, 215), "source"),
    ("Choose + Adsorption. The UI creates a reservoir and a calculation node.", (545, 101), "added"),
    ("Click Declared reservoirs and enter the CO reference energy in the inspector.", (490, 390), "reservoir"),
    ("Click Adsorption energy and map every required input to an existing column.", (790, 215), "adsorption"),
    ("Press Run graph. The recipe calculates all four rows and shows the result below.", (1020, 101), "result"),
    ("Add an alloy recipe. Separate visual lanes keep every node selectable.", (650, 101), "alloy"),
    ("Save the workspace. JSON metadata and a safe HDF snapshot are written together.", (1315, 101), "save"),
    ("Open the project again. Nodes, editable variables, results, and layout are restored.", (1190, 101), "reopen"),
)


def box(draw: ImageDraw.ImageDraw, xy: tuple[int, int, int, int], fill: str, outline: str = "#9ca3af", width: int = 1) -> None:
    draw.rounded_rectangle(xy, radius=7, fill=fill, outline=outline, width=width)


def node(draw: ImageDraw.ImageDraw, x: int, y: int, title: str, kind: str, selected: bool = False) -> None:
    outline = "#2563eb" if selected else "#6b7280"
    box(draw, (x, y, x + 190, y + 76), "white", outline, 4 if selected else 2)
    draw.rectangle((x + 2, y + 2, x + 188, y + 27), fill="#dbeafe" if "source" in kind else "#e8edf3")
    draw.text((x + 9, y + 7), title, font=font(14, True), fill="#111827")
    draw.text((x + 9, y + 39), kind, font=font(11), fill="#374151")


def render(state: str, caption: str, cursor: tuple[int, int]) -> Image.Image:
    image = Image.new("RGB", (W, H), "#f5f6f8")
    d = ImageDraw.Draw(image)
    d.rectangle((0, 0, W, 72), fill="#172554")
    d.text((28, 20), caption, font=font(21, True), fill="white")
    d.rectangle((0, 72, W, 132), fill="#e5e7eb")
    buttons = [(20, "Open data"), (140, "Open project"), (285, "+ Python"), (390, "+ Column"), (500, "+ Adsorption"), (625, "+ Alloy"), (720, "+ Surface alloy"), (980, "Run graph"), (1270, "Save")]
    for x, label in buttons:
        box(d, (x, 87, x + max(92, len(label) * 8 + 18), 119), "white")
        d.text((x + 9, 96), label, font=font(13), fill="#111827")
    d.rectangle((0, 132, 225, 610), fill="#f3f4f6", outline="#cbd5e1")
    d.text((18, 151), "Node palette", font=font(17, True), fill="#111827")
    for i, text in enumerate(("Python transform", "Rename columns", "ASE descriptors", "Gibbs correction", "Filter rows")):
        d.text((20, 190 + i * 34), text, font=font(14), fill="#374151")
    d.rectangle((225, 132, 1040, 610), fill="#f8fafc", outline="#cbd5e1")
    d.rectangle((1040, 132, W, 610), fill="white", outline="#cbd5e1")
    d.text((1060, 151), "Inspector", font=font(18, True), fill="#111827")
    selected = {"source": "source", "added": "reservoir", "reservoir": "reservoir", "adsorption": "adsorption", "result": "adsorption", "alloy": "alloy", "save": "alloy", "reopen": "adsorption"}.get(state)
    node(d, 390, 190, "recipe_tutorial_input.csv", "source.dataframe", selected == "source")
    if state != "source":
        d.line((580, 228, 690, 228), fill="#718096", width=3)
        d.line((580, 228, 580, 368, 390, 368), fill="#718096", width=3)
        node(d, 690, 190, "Adsorption energy", "energy.adsorption", selected == "adsorption")
        node(d, 390, 330, "Declared reservoirs", "source.reservoirs", selected == "reservoir")
    if state in {"alloy", "save", "reopen"}:
        node(d, 690, 390, "Alloy formation", "energy.alloy_formation", selected == "alloy")
        node(d, 390, 490, "Declared reservoirs", "source.reservoirs")
    inspector = {
        "source": [("dataset_id", "recipe_tutorial_input")],
        "reservoir": [("values", '{"CO": -14.0}'), ("energy_basis", "electronic_E"), ("unit", "eV")],
        "added": [("values", "{}"), ("energy_basis", "electronic_E")],
        "adsorption": [("energy_column", "E_adsorbed"), ("surface_reference", "E_clean"), ("stoichiometry", '{"CO": "n_CO"}'), ("output_column", "adsorption_energy")],
        "result": [("output_column", "adsorption_energy"), ("status", "Graph finished: 4 rows")],
        "alloy": [("energy_column", "E_alloy"), ("count_columns", '{"Cu":"n_Cu","Ga":"n_Ga"}'), ("normalization", "per_atom")],
        "save": [("project", "complete-recipes.onepiece.json"), ("snapshot", "complete-recipes.onepiece.h5")],
        "reopen": [("output_column", "adsorption_energy"), ("status", "Project opened successfully")],
    }[state]
    yy = 194
    for name, value in inspector:
        d.text((1060, yy), name, font=font(13, True), fill="#374151")
        box(d, (1060, yy + 20, 1418, yy + 51), "#f9fafb")
        d.text((1068, yy + 27), value, font=font(13), fill="#111827")
        yy += 75
    d.rectangle((0, 610, W, H), fill="white", outline="#9ca3af")
    d.text((18, 626), "Selected node table — 4 rows", font=font(16, True), fill="#111827")
    cols = ["Name", "E_adsorbed", "E_clean", "n_CO"]
    if state in {"result", "alloy", "save", "reopen"}:
        cols.append("adsorption_energy")
    values = [("clean", "-100.0", "-100.0", "0", "0.0"), ("one_CO", "-115.2", "-100.0", "1", "-1.2"), ("two_CO", "-129.0", "-100.0", "2", "-1.0"), ("three_CO", "-143.5", "-100.0", "3", "-1.5")]
    cw = 220
    for j, col in enumerate(cols):
        d.rectangle((18 + j * cw, 660, 18 + (j + 1) * cw, 696), fill="#dbeafe", outline="#94a3b8")
        d.text((26 + j * cw, 670), col, font=font(13, True), fill="#111827")
    for i, row in enumerate(values):
        for j in range(len(cols)):
            d.rectangle((18 + j * cw, 696 + i * 39, 18 + (j + 1) * cw, 735 + i * 39), fill="white", outline="#d1d5db")
            d.text((26 + j * cw, 707 + i * 39), row[j], font=font(13), fill="#111827")
    x, y = cursor
    d.polygon(((x, y), (x + 4, y + 25), (x + 10, y + 17), (x + 18, y + 29), (x + 23, y + 25), (x + 15, y + 14), (x + 27, y + 12)), fill="white", outline="black")
    d.ellipse((x - 10, y - 10, x + 38, y + 38), outline="#ef4444", width=3)
    return image


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    frames: list[Image.Image] = []
    previous = (80, 100)
    for caption, target, state in STEPS:
        count = FPS * SECONDS_PER_STEP
        for i in range(count):
            t = min(1.0, (i + 1) / max(1, FPS * 2))
            cursor = (int(previous[0] + (target[0] - previous[0]) * t), int(previous[1] + (target[1] - previous[1]) * t))
            frames.append(render(state, caption, cursor))
        previous = target
    frames[0].save(OUT, save_all=True, append_images=frames[1:], duration=1000 // FPS, loop=0, optimize=False)
    print(OUT)


if __name__ == "__main__":
    main()
