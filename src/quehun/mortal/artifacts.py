"""Pinned model files. Keep this module usable without the inference extras."""

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

REPOSITORY = "hhim8826/mortal3-b40c192"
REVISION = "7784a9deddf63df03f023474116f715850d3c7a0"


class ModelError(RuntimeError):
    """Local inference is unavailable or the model does not support this decision."""


@dataclass(frozen=True)
class Artifact:
    filename: str
    size: int
    sha256: str

    @property
    def url(self) -> str:
        return f"https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/{self.filename}"

    def verify(self, data: bytes) -> None:
        if len(data) != self.size or hashlib.sha256(data).hexdigest() != self.sha256:
            raise ModelError(f"{self.filename} 文件大小或 SHA-256 校验失败，请重新安装模型。")

    def load(self, directory: Path) -> bytes:
        try:
            with (directory / self.filename).open("rb") as stream:
                data = stream.read(self.size + 1)
        except OSError as exc:
            raise ModelError(
                f"无法读取 {self.filename}，请先运行 python scripts/setup_model.py。"
            ) from exc
        self.verify(data)
        return data


POLICY = Artifact(
    "mortal.onnx", 45_437_193, "ce6c44cb25f9381cb31065a035556df2ea5e86107b44151a8eff8c266e40971e"
)
TENPAI = Artifact(
    "tenpai.onnx", 4_013_332, "50893ddca230bd90c678086bc8e3b9fe229492b5c9f15fe8145149464b8c1cea"
)


def model_dir() -> Path:
    if override := os.environ.get("QUEHUN_MODEL_DIR"):
        return Path(override).expanduser()
    root = Path(__file__).resolve().parents[3]
    if not (root / "pyproject.toml").exists():
        root = Path.cwd()
    return root / "models"
