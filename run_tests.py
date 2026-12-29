"""Run the tests of every project, each in its own folder. Fails if any project fails."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent


def main() -> int:
    # The tests must not use a language model that happens to be set up on this computer.
    env = {name: value for name, value in os.environ.items() if not name.startswith("LLM_")}
    wanted = sys.argv[1:]   # optional: names of the projects to test
    failed = []
    for test_file in sorted(ROOT.glob("*/test_main.py")):
        project = test_file.parent.name
        if wanted and project not in wanted:
            continue
        print(f"\n=== {project} ===", flush=True)
        if subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=test_file.parent, env=env).returncode:
            failed.append(project)
    print("\nFAILED: " + ", ".join(failed) if failed else "\nAll projects passed.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
