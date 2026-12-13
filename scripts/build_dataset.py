"""Create or resume a verified offline four-player self-play dataset."""

import argparse
import json
import sys
from contextlib import nullcontext
from importlib.metadata import PackageNotFoundError
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from quehun.research.dataset import DEFAULT_ROOT, POLICIES, build_dataset  # noqa: E402
from quehun.research.pace import DEFAULT_CORE_PERCENT, LowImpact  # noqa: E402
from quehun.research.parallel import LocalPool  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="生成本地四麻南场研究数据，按整场校验并续跑")
    parser.add_argument(
        "--root", type=Path, default=DEFAULT_ROOT, help="数据目录，默认 data/research/v1"
    )
    parser.add_argument("--first-seed", type=int, default=0, help="首个 64 位无符号种子")
    parser.add_argument("--seeds", type=int, default=1, help="连续种子数，默认 1")
    parser.add_argument(
        "--policy",
        choices=POLICIES,
        default="rules",
        help="同策略 rules 或 mortal，混合阵容 mix0 到 mix3 需独立目录",
    )
    parser.add_argument("--workers", type=int, default=1, help="本地并行进程数，默认 1")
    parser.add_argument(
        "--low-impact", action="store_true", help="默认单核低优先级，间歇采样，系统繁忙时暂停"
    )
    parser.add_argument(
        "--core-percent", type=int, help=f"低负载模式的单核平均占用目标，默认 {DEFAULT_CORE_PERCENT}%%"
    )
    parser.add_argument("--stop-file", type=Path, help="低负载模式下，出现该文件即停止，保留已完成场次")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--cpu-id", type=int, help="单个逻辑处理器编号，默认使用进程允许的首个编号")
    group.add_argument("--cpu-ids", type=int, nargs="+", help="按指定逻辑处理器并行，每核一个限速进程")
    args = parser.parse_args(argv)
    if args.low_impact and args.workers != 1:
        parser.error("低负载模式请保留 --workers 1，提速可用 --cpu-ids 指定多个处理器")
    if not args.low_impact and any(
        value is not None for value in (args.stop_file, args.core_percent, args.cpu_id, args.cpu_ids)
    ):
        parser.error("--stop-file、--core-percent 和处理器编号需要 --low-impact")
    try:
        pace = None
        context = nullcontext(None)
        percent = args.core_percent if args.core_percent is not None else DEFAULT_CORE_PERCENT
        if args.cpu_ids:
            context = LocalPool(args.cpu_ids, core_percent=percent, stop_file=args.stop_file)
        elif args.low_impact:
            pace = LowImpact(stop_file=args.stop_file, core_percent=percent, cpu_id=args.cpu_id)
        with context as pool:
            summary = build_dataset(
                args.root,
                first_seed=args.first_seed,
                seeds=args.seeds,
                policy=args.policy,
                workers=args.workers,
                pace=pace,
                pool=pool,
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
