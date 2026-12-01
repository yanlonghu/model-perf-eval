"""Build GitHub Pages from the same UI, model data and Python engine used locally."""

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    sys.path.insert(0, str(ROOT))
    from perf_eval.browser_api import handle_request

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "docs")
    out = parser.parse_args().out.resolve()
    vendor = ROOT / "docs" / "vendor"
    if out.is_relative_to(vendor):
        parser.error("--out must be outside the bundled runtime directory")
    out.mkdir(parents=True, exist_ok=True)
    if out != vendor.parent:
        shutil.copytree(vendor, out / "vendor", dirs_exist_ok=True)
    static = ROOT / "perf_eval" / "static"
    for name in ("style.css", "app.js", "pages.js", "worker.mjs"):
        shutil.copyfile(static / name, out / name)
    page = (static / "index.html").read_text(encoding="utf-8")
    page = page.replace(
        '<script src="./app.js">', '<script src="./pages.js"></script><script src="./app.js">'
    )
    (out / "index.html").write_text(page, encoding="utf-8")
    (out / ".nojekyll").touch()
    files = {}
    for pattern in (
        "perf_eval/*.py",
        "perf_eval/profiles/*.json",
        "examples/*.json",
    ):
        for path in sorted(ROOT.glob(pattern)):
            if path.name not in {"__main__.py", "web.py"}:
                files[path.relative_to(ROOT).as_posix()] = path.read_text(encoding="utf-8")
    for name, data in (
        ("engine", files),
        ("catalog", handle_request("/api/optimizer")),
        ("examples", handle_request("/api/examples")),
    ):
        (out / (name + ".json")).write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
