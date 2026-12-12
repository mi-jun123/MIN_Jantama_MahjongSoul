"""Download the pinned inference models once, or check a local installation."""

import argparse
import sys
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from quehun.mortal.artifacts import POLICY, TENPAI, Artifact, ModelError, model_dir  # noqa: E402


def install(artifact: Artifact, directory: Path, *, check: bool = False) -> None:
    destination = directory / artifact.filename
    if destination.is_file() or check:
        try:
            artifact.load(directory)
        except ModelError:
            if check:
                raise
            print(f"{artifact.filename} 校验失败，重新下载。")
        else:
            print(f"校验通过 {destination}")
            return

    print(f"下载 {artifact.filename} ({artifact.size / 1e6:.1f} MB)", flush=True)
    with urlopen(artifact.url, timeout=60) as response:
        data = response.read(artifact.size + 1)
    artifact.verify(data)
    directory.mkdir(exist_ok=True, parents=True)
    stream = NamedTemporaryFile(dir=directory, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(data)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"已校验并安装 {destination}")


def main() -> int:
    parser = argparse.ArgumentParser(description="安装本地四麻 Mortal v3 动作模型与听牌预测模型")
    parser.add_argument("--check", action="store_true", help="只校验文件，不联网")
    parser.add_argument("--policy-only", action="store_true", help="跳过听牌预测模型")
    args = parser.parse_args()
    try:
        for artifact in (POLICY,) if args.policy_only else (POLICY, TENPAI):
            install(artifact, model_dir(), check=args.check)
    except (ModelError, OSError, HTTPException) as exc:
        print(f"模型安装或校验失败，{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
