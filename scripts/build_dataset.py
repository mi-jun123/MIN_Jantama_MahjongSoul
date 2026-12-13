"""Create or resume a verified offline four-player self-play dataset."""

import argparse
import json
import sys
from importlib.metadata import PackageNotFoundError
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from quehun.research.dataset import DEFAULT_ROOT, POLICIES, build_dataset  # noqa: E402
from quehun.research.pace import DEFAULT_CORE_PERCENT, LowImpact  # noqa: E402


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
    parser.add_argument(
        "--low-impact", action="store_true", help="单核低优先级，间歇采样，系统繁忙时暂停"
    )
    parser.add_argument(
        "--core-percent", type=int, help=f"低负载模式的单核平均占用目标，默认 {DEFAULT_CORE_PERCENT}%%"
    )
    parser.add_argument("--stop-file", type=Path, help="低负载模式下，出现该文件即停止，保留已完成场次")
    parser.add_argument("--cpu-id", type=int, help="单个逻辑处理器编号，默认使用进程允许的首个编号")
    args = parser.parse_args(argv)
    if args.low_impact and args.workers != 1:
        parser.error("低负载模式只支持 --workers 1")
    if not args.low_impact and any(
        value is not None for value in (args.stop_file, args.core_percent, args.cpu_id)
    ):
        parser.error("--stop-file、--core-percent 和 --cpu-id 需要 --low-impact")
    try:
        pace = None
        if args.low_impact:
            percent = args.core_percent if args.core_percent is not None else DEFAULT_CORE_PERCENT
            pace = LowImpact(stop_file=args.stop_file, core_percent=percent, cpu_id=args.cpu_id)
        summary = build_dataset(
            args.root,
            first_seed=args.first_seed,
            seeds=args.seeds,
            policy=args.policy,
            workers=args.workers,
            pace=pace,
        )
    except KeyboardInterrupt:
        parser.exit(130, "已暂停，完整场次已保留。按原参数重跑可续接。\n")
    except PackageNotFoundError as exc:
        parser.error(f"缺少依赖，无法生成数据，{exc}")
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
