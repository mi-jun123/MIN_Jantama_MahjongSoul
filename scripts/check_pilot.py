"""Run bounded, read-only checks on the M6 design. No training or model export."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from quehun.research.pace import DEFAULT_CORE_PERCENT, LowImpact  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="只读训练前审查，默认单核，低优先级")
    parser.add_argument(
        "--check", choices=("examples", "records", "timing", "branches"), default="examples"
    )
    parser.add_argument("--root", type=Path, help="除 examples 外需要指定已审计的本地数据目录")
    parser.add_argument("--policies", nargs="+", help="records 的示范来源，默认 mortal")
    parser.add_argument("--limit", type=int, help="branches 最多检查的训练场次，默认 32")
    parser.add_argument("--core-percent", type=int, default=DEFAULT_CORE_PERCENT)
    parser.add_argument("--preview", type=int, help="额外核对 branches 的前若干场")
    cores = parser.add_mutually_exclusive_group()
    cores.add_argument("--cpu-id", type=int)
    cores.add_argument("--cpu-ids", type=int, nargs="+", help="只用于 branches，至少两个不同处理器")
    parser.add_argument("--stop-file", type=Path)
    args = parser.parse_args(argv)
    if (args.check == "examples") != (args.root is None):
        parser.error("除 examples 外需要 --root，examples 只接受合成示例")
    if args.policies and args.check != "records":
        parser.error("--policies 只适用于 records")
    if args.limit is not None and (args.check != "branches" or args.limit < 1):
        parser.error("--limit 只适用于 branches 且必须为正整数")
    if args.cpu_ids and args.check != "branches":
        parser.error("--cpu-ids 只适用于 branches")
    if args.preview is not None and (
        args.check != "branches" or not 1 <= args.preview <= (args.limit or 32)
    ):
        parser.error("--preview 只适用于 branches 且应在 1 到场次上限之间")
    try:
        limits = {"core_percent": args.core_percent, "stop_file": args.stop_file}
        pace = None if args.cpu_ids else LowImpact(cpu_id=args.cpu_id, **limits)
        report = {"check": args.check, "training": False}
        if args.check == "examples":
            from quehun.research.action_probe import probe_aliases
            from quehun.research.feature_probe import probe_collisions
            from quehun.research.network_probe import (
                probe_control,
                probe_forward,
                probe_score_target,
                probe_unobserved,
            )

            pace.checkpoint()
            report.update(
                forward=probe_forward(),
                synthetic_outcomes=probe_unobserved(),
                synthetic_points=probe_score_target(),
                duplicate_discards=probe_aliases(),
                synthetic_collisions=probe_collisions(),
                control=probe_control(),
            )
        elif args.check == "records":
            from quehun.research.diagnostics import inspect_demonstrations

            sources = args.policies or ["mortal"]
            report.update(
                split="train",
                policies=sources,
                records=inspect_demonstrations(args.root, policies=sources, pace=pace),
            )
        elif args.check == "timing":
            from quehun.research.timing_probe import inspect_timing

            report.update(
                split="train", policies=["mortal"], timing=inspect_timing(args.root, pace=pace)
            )
        else:
            from quehun.research.branch_probe import inspect_branches
            from quehun.research.parallel import LocalPool

            options = {"limit": args.limit or 32, "preview": args.preview or 0}
            if args.cpu_ids:
                with LocalPool(args.cpu_ids, **limits) as pool:
                    branches = inspect_branches(args.root, pool=pool, **options)
            else:
                branches = inspect_branches(args.root, pace=pace, **options)
            report.update(split="train", policies=["mortal"], branches=branches)
        if pace:
            pace.checkpoint()
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    except KeyboardInterrupt:
        parser.exit(130, "已中止审查。\n")
    except (ImportError, ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
