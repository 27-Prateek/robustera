"""Generates the terminal screenshots in docs/assets/ from REAL command output.

It runs `robustera init` with scripted answers on scikit-learn's bundled wine dataset,
then `robustera run` and `robustera replay` on the config the wizard wrote, and renders
what the commands printed as SVG. Nothing is edited by hand.

    python docs/assets/src/make_screenshots.py
"""

from __future__ import annotations

import io
import json
import os
import re
import tempfile
from pathlib import Path

from rich.console import Console
from rich.text import Text
from typer.testing import CliRunner

from robustera.cli.main import app
from robustera.cli.render import render_replay, render_run

ASSETS = Path(__file__).resolve().parent.parent
# wine dataset, defaults, accuracy, measure the clean score, accept its suggestion,
# missing values + noise with default ranges, standard budget, default output folder
ANSWERS = ["4", "2", "", "", "", "1", "", "", "", "", "", "", "", "", ""]


def svg(text: str, title: str, out: Path, width: int = 100) -> None:
    console = Console(
        record=True, width=width, force_terminal=True, color_system="truecolor", file=io.StringIO()
    )
    console.print(Text.from_ansi(text), soft_wrap=False, overflow="fold")
    doc = console.export_svg(title=title, font_aspect_ratio=0.6)
    # no third-party font download when the image is viewed: local monospace fonts only
    doc = re.sub(r"@font-face\s*\{[^}]*\}", "", doc)
    doc = doc.replace("Fira Code", "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace")
    out.write_text(doc, encoding="utf-8")


def main() -> None:
    runner = CliRunner()
    with tempfile.TemporaryDirectory() as tmp:
        cwd = os.getcwd()
        os.chdir(tmp)
        try:
            r = runner.invoke(
                app, ["init", "--no-check"], input="\n".join(ANSWERS) + "\n", color=True
            )
            assert r.exit_code == 0, r.output
            # the test runner echoes each typed answer after its prompt, as a terminal does
            init_text = "$ robustera init\n" + r.output.rstrip()
            r = runner.invoke(app, ["run", "robustera.yaml", "-q", "-f", "json"])
            assert r.exit_code in (0, 1), r.output
            out = json.loads(r.stdout)["output"]
            doc = json.loads((Path(out) / "report.json").read_text(encoding="utf-8"))
            run_text = "$ robustera run robustera.yaml\n" + render_run(
                doc, "robustera_runs/wine", colour=True, stream=_Utf8()
            )
            r = runner.invoke(app, ["replay", out, "-f", "json"])
            rep = json.loads(r.stdout)
            replay_text = "$ robustera replay robustera_runs/wine\n" + render_replay(
                rep, colour=True, stream=_Utf8()
            )
        finally:
            os.chdir(cwd)
    svg(init_text, "robustera init", ASSETS / "demo-init.svg", width=92)
    svg(run_text + "\n\n" + replay_text, "robustera run", ASSETS / "demo-run.svg", width=104)


class _Utf8:
    encoding = "utf-8"

    def isatty(self) -> bool:
        return True


if __name__ == "__main__":
    main()
