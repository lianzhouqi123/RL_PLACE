import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_18D_RESULT_DIR = PROJECT_ROOT / "result" / "rbf_paper_1_18d"
DEFAULT_12D_ACCEPTED_CONFIG = (
    PROJECT_ROOT
    / "result"
    / "rbf_paper_1"
    / "auto_run_paper"
    / "latest"
    / "rbf_weight_accepted.json"
)


def _has_option(args: list[str], *option_names: str) -> bool:
    option_set = set(option_names)
    for item in args:
        if item in option_set:
            return True
        if any(item.startswith(f"{option}=") for option in option_set):
            return True
    return False


def main() -> None:
    args = list(sys.argv[1:])
    injected_args: list[str] = []

    if not _has_option(args, "--parameter-scope"):
        injected_args.extend(["--parameter-scope", "full_18d"])
    if not _has_option(args, "--result-dir"):
        injected_args.extend(["--result-dir", str(DEFAULT_18D_RESULT_DIR)])
    if (
        not _has_option(args, "--base-config-path")
        and DEFAULT_12D_ACCEPTED_CONFIG.exists()
    ):
        injected_args.extend(["--base-config-path", str(DEFAULT_12D_ACCEPTED_CONFIG)])

    sys.argv = [str(Path(__file__).with_name("demo_auto_run_rbf_onpolicy_paper.py"))]
    sys.argv.extend(injected_args)
    sys.argv.extend(args)

    import old_method.demo_auto_run_rbf_onpolicy_paper as runner

    runner.main()


if __name__ == "__main__":
    main()
