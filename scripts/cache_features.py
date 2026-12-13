"""Prepare one verified local partition without running a model or training."""

import argparse
import json
import sys
from contextlib import nullcontext
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from quehun.research.dataset import DEFAULT_ROOT, POLICIES  # noqa: E402
from quehun.research.pace import DEFAULT_CORE_PERCENT, LowImpact  # noqa: E402
from quehun.research.parallel import LocalPool  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="低优先级缓存单一策略的训练或验证分区，默认单进程")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="只读数据目录")
    parser.add_argument("--cache-dir", type=Path, help="独立缓存目录，默认 data/research/cache-v1")
    parser.add_argument("--split", choices=("train", "validation"), required=True)
    parser.add_argument("--policy", choices=POLICIES, required=True)
    parser.add_argument("--audit", type=Path, help="可选，完成重放和采样摘要比对的审计 JSON")
    parser.add_argument("--stop-file", type=Path, help="出现该文件即停止，保留已完成的场次")
    cpus = parser.add_mutually_exclusive_group()
    cpus.add_argument("--cpu-id", type=int, help="指定逻辑核编号，默认第一个允许的逻辑核")
    cpus.add_argument("--cpu-ids", type=int, nargs="+", help="并行时为每个进程指定不同的逻辑核编号")
    parser.add_argument(
        "--core-percent",
        type=int,
        default=DEFAULT_CORE_PERCENT,
        help=f"单核平均 CPU 时间目标，默认 {DEFAULT_CORE_PERCENT}%%",
    )
    args = parser.parse_args(argv)
    try:
        audit = None
        if args.audit:
            audit = json.loads(args.audit.read_bytes())
            if not isinstance(audit, dict):
                raise ValueError("需要 JSON 对象格式的审计报告")
        limits = dict(stop_file=args.stop_file, core_percent=args.core_percent)
        if args.cpu_ids:
            pace = None
            context = LocalPool(args.cpu_ids, **limits)
        else:
            pace = LowImpact(cpu_id=args.cpu_id, **limits)
            context = nullcontext(None)
        with context as pool:
            # Establish native thread limits before importing NumPy.
            from quehun.research.cache import DEFAULT_CACHE, build_cache

            summary = build_cache(
                args.root,
                split=args.split,
                policy=args.policy,
                cache_dir=args.cache_dir or DEFAULT_CACHE,
                pace=pace,
                pool=pool,
                audit=audit,
            )
    except KeyboardInterrupt:
        parser.exit(130, "已中断，完整场次缓存已保留，可按原参数续跑。\n")
    except (ImportError, ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
