"""Look up POPKIN run parameters without importing stellar or Galactic kernels."""

import argparse

from . import describe, search
from .config.reference import MODES


def main():
    parser = argparse.ArgumentParser(prog="python -m popkin")
    actions = parser.add_subparsers(required=True)
    for fn in (describe, search):
        cmd = actions.add_parser(fn.__name__, help=fn.__doc__)
        cmd.set_defaults(action=fn)
        cmd.add_argument("--mode", choices=[cls.program for cls in MODES])
        if fn is search:
            cmd.add_argument("query", nargs="?", default="")
        else:
            cmd.add_argument("query", metavar="name")
    args = parser.parse_args()
    try:
        args.action(args.query, mode=args.mode)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
