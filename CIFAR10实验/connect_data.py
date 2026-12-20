"""Link a verified external CIFAR-10 archive or model to its experiment path."""

import argparse
import hashlib
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "data" / "cifar-10-binary.tar.gz"
SHA256 = "c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd"
MODELS = {
    "ddpm": (ROOT / "data/diffusion_pytorch_model.safetensors",
             "1558dbe3fb093b0857d473e376b711eeda1b186c557be5e85b3a56300cd49f0f"),
    "second": (ROOT / "方法学补试/CIFAR第二检查点/model/second.bin",
               "7f3a2fc555071b0dcd09aba915f9d2bfc4b328a4c355aeecf0cca1fc04aaa3fe"),
    "resnet56": (ROOT / "采样器复核/评价器/cifar10_resnet56-187c023a.pt",
                 "187c023aee0c9cf3093a682d9447a538cbaf5489f7ae78a7df4edf2246ce380b"),
}


def connect(source: Path, target: Path, *, check_only: bool = False,
            model_sha256: str | None = None) -> None:
    source = source.expanduser().resolve(strict=True)
    if not source.is_file():
        raise ValueError(f"需要文件路径，收到 {source}")
    with source.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != (model_sha256 or SHA256):
            if model_sha256:
                raise ValueError(f"模型权重校验失败。预期 SHA-256 为 {model_sha256}")
            raise ValueError("文件校验失败。请使用官方 CIFAR-10 binary version，保留 tar.gz 格式。")
    if check_only:
        return
    if target.is_symlink() or target.exists():
        if target.resolve() != source:
            raise FileExistsError(f"已有其他文件或链接，未覆盖 {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    target.symlink_to(source)


def main() -> None:
    parser = argparse.ArgumentParser(description="校验外部数据包或模型权重并建立本地符号链接。")
    parser.add_argument("source", type=Path, nargs="?", help="外部文件路径，省略时检查现有接入路径")
    parser.add_argument("--model", choices=MODELS, help="接入指定模型。省略时接入 CIFAR-10 数据包")
    parser.add_argument("--check", action="store_true", help="只校验文件，不建立链接")
    args = parser.parse_args()
    if args.model:
        target, model_sha256 = MODELS[args.model]
        source = args.source or target
    else:
        target, model_sha256 = ARCHIVE, None
        source = args.source or Path(os.getenv("CIFAR10_ARCHIVE") or ARCHIVE)
    try:
        connect(source, target, check_only=args.check, model_sha256=model_sha256)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(f"{exc}。详见项目根目录的《数据接入.md》。")
    print(f"SHA-256 校验通过。{source}")
    if not args.check:
        print(f"接入路径已就绪。{target}")


if __name__ == "__main__":
    main()
