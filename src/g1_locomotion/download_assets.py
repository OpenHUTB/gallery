"""检查并自动下载宇树 G1 12-DoF 模型所需的 STL 网格文件。

为了保持仓库轻量（避免向 Git 提交约 24 MB 的二进制 STL 文件），
meshes/ 目录下的 STL 文件被 .gitignore 忽略。首次运行 main.py 或单独
执行本脚本时，会自动从 unitreerobotics/unitree_rl_gym 拉取缺失的网格。
"""

from __future__ import annotations

import sys
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

RAW_BASE_URL = (
    "https://raw.githubusercontent.com/unitreerobotics/unitree_rl_gym/main/"
    "resources/robots/g1_description/meshes"
)


def list_required_meshes(xml_path: Path) -> list[str]:
    """解析 g1_12dof.xml 中所有 <mesh file="..."/> 引用的 STL 文件名。"""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    meshes: list[str] = []
    seen: set[str] = set()
    for elem in root.findall("./asset/mesh"):
        filename = elem.get("file")
        if filename and filename not in seen:
            seen.add(filename)
            meshes.append(filename)
    return meshes


def ensure_assets(module_dir: Path | None = None, timeout: float = 30.0) -> None:
    """确保 g1_12dof.xml 引用的所有 STL 网格文件已存在于本地。"""
    if module_dir is None:
        module_dir = Path(__file__).resolve().parent

    desc_dir = module_dir / "assets" / "g1_description"
    xml_path = desc_dir / "g1_12dof.xml"
    mesh_dir = desc_dir / "meshes"

    if not xml_path.exists():
        raise FileNotFoundError(f"未找到机器人模型描述文件：{xml_path}")

    mesh_dir.mkdir(parents=True, exist_ok=True)
    required = list_required_meshes(xml_path)
    missing = [name for name in required if not (mesh_dir / name).is_file()]

    if not missing:
        print(f"[assets] 已就绪：{len(required)} 个 G1 STL 网格文件均已存在。")
        return

    print(
        f"[assets] 检测到缺失 {len(missing)}/{len(required)} 个 STL 网格文件，"
        "正在从 GitHub 下载..."
    )
    for idx, name in enumerate(missing, start=1):
        url = f"{RAW_BASE_URL}/{name}"
        target = mesh_dir / name
        tmp = target.with_suffix(target.suffix + ".part")
        print(f"  [{idx}/{len(missing)}] 下载 {name} ...", flush=True)
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                tmp.write_bytes(resp.read())
            tmp.replace(target)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            raise RuntimeError(
                f"下载网格文件失败：{url}\n"
                f"错误详情：{exc}\n"
                "提示：国内访问 GitHub raw 可能较慢或被拦截，"
                "请开启 Steam++ (Watt Toolkit) 或其他代理后重试，"
                "或手动从 unitreerobotics/unitree_rl_gym 的 "
                "resources/robots/g1_description/meshes/ 目录复制相应 STL 文件到：\n"
                f"  {mesh_dir}"
            ) from exc

    print(f"[assets] 下载完成，全部 {len(required)} 个 STL 网格文件已就绪。")


def main() -> int:
    try:
        ensure_assets()
        return 0
    except Exception as exc:
        print(f"[错误] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
