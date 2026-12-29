"""Generate both reports and a comparison using the offline baseline."""
from ai_eval.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["--compare", "--version", "v2", "--output", "reports"]))
