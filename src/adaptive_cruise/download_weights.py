"""下载可选的 UFLD 车道线检测权重文件 culane_18.pth（约 170 MB）。

为保持 Gallery 仓库轻量且符合 GitHub 单文件大小限制，culane_18.pth 被
.gitignore 忽略。若需开启车道线叠加显示，运行本脚本自动下载到 models/ 目录即可。
"""

from __future__ import annotations

import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

GDRIVE_FILE_ID = "1zXBRTw50WOzvUp6XKsi8Zrk3MUC3uFuq"
DOWNLOAD_URL = (
    f"https://drive.usercontent.google.com/download"
    f"?id={GDRIVE_FILE_ID}&export=download&confirm=t"
)


def download_culane_weights(target_path: Path | None = None, timeout: float = 60.0) -> Path:
    if target_path is None:
        target_path = Path(__file__).resolve().parent / "models" / "culane_18.pth"

    target_path.parent.mkdir(parents=True, exist_ok=True)
    if target_path.is_file() and target_path.stat().st_size > 100 * 1024 * 1024:
        print(f"[weights] 已存在：{target_path} ({target_path.stat().st_size / 1024 / 1024:.1f} MB)")
        return target_path

    tmp_path = target_path.with_suffix(".pth.part")
    print(f"[weights] 正在从 Google Drive 下载 culane_18.pth 到 {target_path} ...")
    try:
        req = urllib.request.Request(DOWNLOAD_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp, tmp_path.open("wb") as out:
            shutil.copyfileobj(resp, out, length=1024 * 1024)
        size_mb = tmp_path.stat().st_size / (1024 * 1024)
        if size_mb < 100:
            tmp_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"下载的文件大小异常（仅 {size_mb:.2f} MB），可能是网络拦截或限流。"
            )
        tmp_path.replace(target_path)
        print(f"[weights] 下载完成：{target_path} ({size_mb:.1f} MB)")
        return target_path
    except (urllib.error.URLError, TimeoutError, OSError, RuntimeError) as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"下载 culane_18.pth 失败：{exc}\n"
            "请手动下载并放置到 src/adaptive_cruise/models/culane_18.pth：\n"
            f"  - Google Drive: https://drive.google.com/file/d/{GDRIVE_FILE_ID}/view?usp=sharing\n"
            "  - 百度网盘: https://pan.baidu.com/s/19Ig0TrV8MfmFTyCvbSa4ag （提取码: w9tw）"
        ) from exc


def main() -> int:
    try:
        download_culane_weights()
        return 0
    except Exception as exc:
        print(f"[错误] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
