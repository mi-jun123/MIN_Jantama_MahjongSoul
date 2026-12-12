"""离线半庄配对评测与自我对弈，逐场保存断点。"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from quehun.research.arena import policy, run_arena, run_selfplay  # noqa: E402

BUILT_INS = ("rules", "mortal", "safe")


def _describe(row):
    return (
        f"均顺 {row['mean_place']:.3f}，四位率 {row['fourth_rate']:.1%}，"
        f"一位率 {row['first_rate']:.1%}，场均净点 {row['mean_net_points']:+.1f}，"
        f"场均放铳局净损失 {row['mean_deal_in_loss']:.1f}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--candidate", choices=BUILT_INS, help="受测策略，默认 safe")
    target.add_argument("--candidate-model", type=Path, help="本地固化的 .npz 候选权重")
    parser.add_argument("--baseline", choices=BUILT_INS, help="配对基准，默认 rules")
    parser.add_argument("--pool", choices=("train", "holdout"), help="对手池，默认 train")
    parser.add_argument("--opponents", choices=BUILT_INS, nargs="+", help="每个对手独立成组")
    parser.add_argument("--self-play", action="store_true", help="四家均使用受测策略")
    parser.add_argument("--seeds", type=int, help="连续种子总数，默认 1")
    parser.add_argument("--first-seed", type=int, help="起始种子，默认 1")
    parser.add_argument("--seed-list", type=int, nargs="+", help="明确列出独立种子")
    parser.add_argument("--workers", type=int, default=1, help="本地并发进程数，默认 1")
    parser.add_argument("--output", type=Path, help="JSON 报告路径，默认在 reports/ 下按实验编号命名")
    args = parser.parse_args()
    if args.self_play and (args.pool or args.opponents or args.baseline):
        parser.error("自我对弈不指定基准或固定对手池")
    if args.seed_list is not None:
        if args.first_seed is not None or args.seeds is not None:
            parser.error("明确指定种子列表时不能同时指定种子范围")
        seeds = args.seed_list
    else:
        first = 1 if args.first_seed is None else args.first_seed
        count = 1 if args.seeds is None else args.seeds
        if first < 0 or count < 1 or first + count > 2**64:
            parser.error("需要有效的 64 位无符号种子范围")
        seeds = range(first, first + count)
    if args.candidate_model:
        if not args.candidate_model.is_file():
            parser.error("找不到本地候选权重")
        candidate = policy("candidate", model_path=args.candidate_model)
    else:
        candidate = policy(args.candidate or "safe")
    pool = args.pool or "train"
    try:
        if args.self_play:
            report = run_selfplay(seeds, player=candidate, workers=args.workers, output=args.output)
        else:
            rivals = args.opponents or (["rules"] if pool == "train" else ["safe"])
            report = run_arena(
                seeds,
                candidate=candidate,
                baseline=policy(args.baseline or "rules"),
                opponents=[policy(name) for name in rivals],
                pool=pool,
                workers=args.workers,
                output=args.output,
            )
    except (ValueError, FileExistsError) as error:
        parser.error(str(error))
    path = (
        args.output
        or Path("reports") / f"arena-{report['experiment']['pool']}-{report['run_id'][:12]}.json"
    )
    print(f"共 {report['matches']} 个完整半庄。报告已写入 {path}")
    for name, group in report["groups"].items():
        if args.self_play:
            print(f"{name} 自我对弈，{group['seeds']} 个种子。" + _describe(group["summary"]))
        else:
            print(f"对手组 {name}，{group['seeds']} 个配对种子。")
            print("基准  " + _describe(group["baseline"]))
            print("候选  " + _describe(group["candidate"]))
            delta = group["candidate_minus_baseline"]
            print(
                f"候选减基准  均顺 {delta['mean_place']:+.3f}，"
                f"四位率 {delta['fourth_rate'] * 100:+.2f} 个百分点，"
                f"场均净点 {delta['mean_net_points']:+.1f}"
            )
            if group["paired_bootstrap_95"] is not None:
                lo, hi = group["paired_bootstrap_95"]["fourth_rate"]
                print(f"四位率差值的 95% 区间为 [{lo * 100:+.2f}, {hi * 100:+.2f}] 个百分点。")
        print(group["note"])


if __name__ == "__main__":
    main()
