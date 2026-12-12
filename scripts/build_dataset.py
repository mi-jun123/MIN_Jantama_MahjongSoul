"""Create or resume a verified offline four-player self-play dataset."""

import argparse
import json
import sys
from importlib.metadata import PackageNotFoundError
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from quehun.research.dataset import DEFAULT_ROOT, POLICIES, build_dataset  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="生成本地四麻南场研究数据，按整场校验并续跑")
    parser.add_argument(
        "--root", type=Path, default=DEFAULT_ROOT, help="数据目录，默认 data/research/v1"
    )
    parser.add_argument("--first-seed", type=int, default=0, help="首个 64 位无符号种子")
    parser.add_argument("--seeds", type=int, default=1, help="连续种子数，默认 1")
    parser.add_argument(
        "--policy", choices=POLICIES, default="rules", help="四家使用同一策略，默认 rules"
    )
    parser.add_argument("--workers", type=int, default=1, help="本地并行进程数，默认 1")
    args = parser.parse_args(argv)
    try:
        summary = build_dataset(**vars(args))
    except PackageNotFoundError as exc:
        parser.error(f"缺少依赖，无法生成数据，{exc}")
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
