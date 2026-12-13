"""Audit a fixed M5 dataset, optionally replaying every match on selected cores."""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from quehun.research.audit import audit_dataset  # noqa: E402
from quehun.research.dataset import DEFAULT_ROOT  # noqa: E402
from quehun.research.pace import DEFAULT_CORE_PERCENT, LowImpact  # noqa: E402
from quehun.research.parallel import LocalPool  # noqa: E402


def _output_path(path: Path, root: Path) -> Path:
    if path.anchor.startswith(("\\\\", "//")) or (os.name == "nt" and ":" in path.name):
        raise ValueError("审计报告只允许保存到本地普通文件")
    if path.suffix.lower() != ".json" or path.is_symlink():
        raise ValueError("审计报告必须是新的本地 .json 文件")
    target = path.resolve()
    if target.anchor.startswith(("\\\\", "//")) or target.is_relative_to(root.resolve()):
        raise ValueError("请在数据目录之外选择独立的本地报告路径")
    if target.exists():
        raise FileExistsError("报告已存在，请选择新文件名")
    return target


def _publish(path: Path, report: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # The link is created only if the final name is still free. Never truncate
    # an earlier report, even when two audits finish at the same time.
    temp = tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False)
    try:
        with temp:
            temp.write(report + "\n")
            temp.flush()
            os.fsync(temp.fileno())
        os.link(temp.name, path)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="逐场审计本地 M5 数据，只输出覆盖统计和内容摘要")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="只读数据目录")
    parser.add_argument("--output", type=Path, help="可选，数据目录之外的新 JSON 文件")
    parser.add_argument("--replay", action="store_true", help="按记录动作逐个决策重放，不调用模型")
    parser.add_argument(
        "--expect-run",
        type=Path,
        action="append",
        help="完整生成摘要文件，每种策略提供一次并覆盖所有场次",
    )
    parser.add_argument("--low-impact", action="store_true", help="低优先级，默认单核，系统繁忙时暂停")
    parser.add_argument(
        "--cpu-ids", type=int, nargs="+", help="并行审计使用的逻辑处理器编号，至少两个不同编号"
    )
    parser.add_argument(
        "--core-percent", type=int, help=f"低负载模式的单核平均占用目标，默认 {DEFAULT_CORE_PERCENT}%%"
    )
    parser.add_argument("--stop-file", type=Path, help="低负载模式下，出现该文件即停止")
    args = parser.parse_args(argv)
    if (args.cpu_ids or args.stop_file or args.core_percent is not None) and not args.low_impact:
        parser.error("--cpu-ids、--stop-file 和 --core-percent 需要 --low-impact")
    try:
        target = _output_path(args.output, args.root) if args.output else None
        expected = None
        if args.expect_run:
            expected = [json.loads(path.read_bytes()) for path in args.expect_run]
        percent = args.core_percent if args.core_percent is not None else DEFAULT_CORE_PERCENT
        if args.cpu_ids:
            with LocalPool(args.cpu_ids, core_percent=percent, stop_file=args.stop_file) as pool:
                summary = audit_dataset(args.root, replay=args.replay, pool=pool, expected_runs=expected)
        else:
            pace = LowImpact(stop_file=args.stop_file, core_percent=percent) if args.low_impact else None
            summary = audit_dataset(args.root, replay=args.replay, pace=pace, expected_runs=expected)
        report = json.dumps(summary, ensure_ascii=False, indent=2)
        if target:
            _publish(target, report)
        print(report)
    except KeyboardInterrupt:
        parser.exit(130, "已中止审计，未更改任何场次。\n")
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
