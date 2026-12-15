"""Set the product version in VERSION and in the files whose compilers cannot read it.

    python apps/set_version.py 0.3.7
"""
import re
import sys

from common import ROOT, VERSIONED, check_versions


def main(value: str) -> None:
    if not re.fullmatch(r"\d+\.\d+\.\d+", value):
        raise SystemExit("Use a version like 0.3.7")
    (ROOT / "VERSION").write_text(value + "\n", encoding="utf8")
    for name, patterns in VERSIONED.items():
        path = ROOT / name
        text = path.read_text(encoding="utf8")
        for pattern in patterns:
            text, count = re.subn(pattern, lambda m: m.group(0).replace(m.group(1), value), text)
            if count != 1:
                raise SystemExit(f"Expected one match for {pattern} in {name}, found {count}")
        path.write_text(text, encoding="utf8")
    check_versions()
    print("Version", value)


if __name__ == "__main__":
    main(*sys.argv[1:2] or [""])
