"""Allow `python -m toxsb serve|check|config`."""

from toxsb.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
