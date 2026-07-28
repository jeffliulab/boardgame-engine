"""交稿前的 README 机器检查。规范见 `~/agent-rules` 的 `workflows/github.md`。

跑法：

    python docs/check_readme.py            # 查工作区（含刚 git add 的）
    python docs/check_readme.py origin/main  # 查某个 ref —— 推送后拿它复验默认分支

## ⛔ 为什么链接必须按「git 里的内容」查，而不是按本地文件系统

用 `os.path.exists()` 验图片会**全绿**，但那几张图可能**从来没 `git add` 过**——
本地看得见，GitHub 上是裂图。**别人看到的是仓库里的内容，不是你硬盘上的内容。**
所以这里一律走 `git ls-files` / `git ls-tree`。

⚠️ 判存在**别用 `git cat-file -e`**：目录和子模块不是 blob，一律查不到，
会把 `src/boardgame/` 这类正常引用误报成失效。

## ⚠️ 用 headless 截图目验时，徽章"竖着排"多半是假警报

规范要求交稿前把页面渲染成图片从头读一遍。真做的时候会看到一个很唬人的现象：
GitHub 页面上那排徽章**竖成了一列**。⛔ 别急着改 markdown——2026-07-28 实测过，
那是 headless 截图的假象，不是用户看到的样子。

判据（本仓实测过的三步）：

1. 问渲染 API 要 HTML：`gh api -X POST /markdown -f mode=gfm -f text="..."`。
   如果输出里徽章之间是空格、同在一个 `<p>` 里，那 markdown 就是对的。
   ⚠️ 如果输出里有 `<br>`，那才是真问题——**GFM 把单个换行当硬换行**，
   徽章写在连续多行上就会被塞进 `<br>`，要合并成一行空格分隔。
2. 直接从 shields.io 取同样两张图做对照页，headless 截一张：**它们是并排的**。
3. 差别在 GitHub 的 **camo 代理**：那些 `camo.githubusercontent.com` 的图慢、
   会被限流，在 `--virtual-time-budget` 内没加载完，布局就按"没有尺寸"算，于是换行。

结论：**HTML 对了就是对了**，截图里的竖排看看就行。

## 文体门槛是怎么来的

不是拍的，是量出来的。2026-07-27 实测两份同领域旗舰仓：
Isaac Lab 141 行 / 7 行表格 / 5 处加粗；Unitree RL Lab 150 行 / 3 行表格 / 3 处加粗。
所以门槛定在「约 150 行、表格不到 10 行、加粗个位数」——
写出 500 行、50 行表格、上百处加粗，那不是详尽，是把 README 写成了规格表。
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

#: 两份 README。第一份是 GitHub 首页显示的那一份。
READMES = ("README.md", "README_zh.md")

#: 文体门槛（见模块头：量标杆量出来的，不是拍的）。
#: 留了一点余量——标杆是 141/150 行，这里给 190。
MAX_LINES = 190
MAX_TABLE_ROWS = 12
MAX_BOLD = 24

#: 只检查仓内的相对链接。外链、锚点、mailto 不在本脚本范围内。
_LINK = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
_BOLD = re.compile(r"\*\*[^*]+\*\*")


def tracked_paths(ref: str | None) -> set[str]:
    """仓里**已入库**的路径集合（含目录前缀，方便判断目录引用）。"""
    if ref:
        out = subprocess.run(
            ["git", "ls-tree", "-r", "--name-only", ref],
            cwd=ROOT, capture_output=True, text=True, check=True,
        ).stdout
    else:
        out = subprocess.run(
            ["git", "ls-files", "--cached"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        ).stdout
    files = {line for line in out.splitlines() if line}
    # 目录本身不是 blob，但 `[legacy/](legacy/)` 这类引用是合法的，所以把前缀也算进来
    dirs = {str(Path(f).parent) for f in files} | {
        "/".join(Path(f).parts[:i]) for f in files for i in range(1, len(Path(f).parts))
    }
    return files | dirs


def read(name: str, ref: str | None) -> str | None:
    if ref:
        result = subprocess.run(
            ["git", "show", f"{ref}:{name}"], cwd=ROOT, capture_output=True, text=True
        )
        return result.stdout if result.returncode == 0 else None
    path = ROOT / name
    return path.read_text(encoding="utf-8") if path.exists() else None


def check(ref: str | None) -> list[str]:
    problems: list[str] = []
    known = tracked_paths(ref)
    heading_counts: dict[str, int] = {}

    for name in READMES:
        text = read(name, ref)
        if text is None:
            problems.append(f"{name}：不存在（{'ref ' + ref if ref else '工作区'}）")
            continue

        lines = text.split("\n")
        tables = [line for line in lines if line.lstrip().startswith("|")]
        bolds = _BOLD.findall(text)
        heading_counts[name] = sum(1 for line in lines if line.startswith("## "))

        if len(lines) > MAX_LINES:
            problems.append(f"{name}：{len(lines)} 行，超过门槛 {MAX_LINES}")
        if len(tables) > MAX_TABLE_ROWS:
            problems.append(f"{name}：表格 {len(tables)} 行，超过门槛 {MAX_TABLE_ROWS}")
        if len(bolds) > MAX_BOLD:
            problems.append(f"{name}：加粗 {len(bolds)} 处，超过门槛 {MAX_BOLD}")

        # 语言切换：两个 badge 都得在，且互相指对
        if "README.md" not in text or "README_zh.md" not in text:
            problems.append(f"{name}：缺语言切换入口（两个 badge 都要有）")

        for target in _LINK.findall(text):
            if target.startswith(("http://", "https://", "#", "mailto:")):
                continue
            clean = target.split("#")[0].rstrip("/")
            if not clean:
                continue
            # README 里的相对链接以仓根为基准（两份 README 都在根上）
            if clean not in known:
                problems.append(f"{name}：链接指向未入库的路径 → {target}")

        # ⛔ 只数开头那道反引号：闭合行天生不带语言标记，一起数会凭空多出一倍
        fences = [line for line in lines if line.startswith("```")]
        unmarked = sum(1 for f in fences[::2] if f.strip() == "```")
        if unmarked:
            problems.append(f"{name}：{unmarked} 个代码块没写语言标记")

    if len(heading_counts) == 2 and len(set(heading_counts.values())) != 1:
        problems.append(f"两份 README 的二级标题数不等：{heading_counts}")

    return problems


def main() -> int:
    ref = sys.argv[1] if len(sys.argv) > 1 else None
    where = f"ref `{ref}`" if ref else "工作区（git index）"
    problems = check(ref)

    for name in READMES:
        text = read(name, ref)
        if text is None:
            continue
        lines = text.split("\n")
        print(
            f"{name:<14} {len(lines):>4} 行  "
            f"表格 {sum(1 for x in lines if x.lstrip().startswith('|')):>3} 行  "
            f"加粗 {len(_BOLD.findall(text)):>3} 处  "
            f"二级标题 {sum(1 for x in lines if x.startswith('## ')):>2} 个"
        )
    print(f"门槛：{MAX_LINES} 行 / {MAX_TABLE_ROWS} 行表格 / {MAX_BOLD} 处加粗（检查对象：{where}）")

    if problems:
        print("\n❌ 不合格：")
        for p in problems:
            print("  -", p)
        return 1
    print("\n✅ 全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
