#!/usr/bin/env python3
"""检查 notes/ 与 figures/ 的一致性：插图引用、图源清单、Markdown 基本卫生。

在仓库根目录执行：python3 tests/check.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTES = ROOT / "notes"
FIGURES = ROOT / "figures"

IMG_RE = re.compile(r"!\[[^\]]*\]\(([^)\s]+)\)")
EMOJI_RE = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF]")
DISPLAY_RE = re.compile(r"\$\$.*?\$\$", re.DOTALL)
FENCE_RE = re.compile(r"^```.*?^```", re.DOTALL | re.MULTILINE)

problems: list[str] = []


def fail(message: str) -> None:
    problems.append(message)


def strip_code(text: str) -> str:
    return FENCE_RE.sub("", text)


def check_markdown(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    if not text.endswith("\n"):
        fail(f"{path}: 文件末尾缺少换行")
    if "\t" in text:
        fail(f"{path}: 含有制表符")
    for number, line in enumerate(text.splitlines(), 1):
        if line != line.rstrip():
            fail(f"{path}:{number}: 行尾有多余空白")
        if EMOJI_RE.search(line):
            fail(f"{path}:{number}: 出现 emoji")

    body = strip_code(text)
    if body.count("$$") % 2:
        fail(f"{path}: 独立公式的 $$ 未成对")
    if DISPLAY_RE.sub("", body).count("$") % 2:
        fail(f"{path}: 行内公式的 $ 未成对")


def check_images(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    used: set[Path] = set()
    for ref in IMG_RE.findall(text):
        if ref.startswith(("http://", "https://")):
            continue
        target = (path.parent / ref).resolve()
        used.add(target)
        if not target.exists():
            fail(f"{path}: 引用的插图不存在：{ref}")
    images = path.parent / "images"
    if not images.is_dir():
        return
    for svg in sorted(images.glob("*.svg")):
        if svg.resolve() not in used:
            fail(f"{svg}: 没有被任何笔记引用")


def check_parts() -> None:
    order_file = FIGURES / "parts-order.txt"
    if not order_file.exists():
        fail("figures/parts-order.txt 缺失")
        return
    order = [line.strip() for line in order_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    existing = {path.stem for path in (FIGURES / "parts").glob("*.tex")}

    for name in order:
        if name not in existing:
            fail(f"parts-order.txt 列出但文件不存在：parts/{name}.tex")
    for name in sorted(existing - set(order)):
        fail(f"parts/{name}.tex 未列入 parts-order.txt")

    for name in order:
        part = FIGURES / "parts" / f"{name}.tex"
        if not part.exists():
            continue
        text = part.read_text(encoding="utf-8")
        outs = re.findall(r"^%out (\S+)$", text, re.MULTILINE)
        if len(outs) != 1:
            fail(f"{part}: 必须恰好有一行 %out，实际 {len(outs)} 行")
            continue
        if "/" not in outs[0]:
            fail(f"{part}: %out 必须形如 章节/图片名")
            continue
        chapter, figure = outs[0].split("/", 1)
        svg = NOTES / chapter / "images" / f"{figure}.svg"
        if not svg.exists():
            fail(f"{part}: 缺少导出的 {svg.relative_to(ROOT)}（运行 sh figures/export.sh）")
        if text.count("\\begin{tikzpicture}") != 1 or text.count("\\end{tikzpicture}") != 1:
            fail(f"{part}: 必须恰好包含一个 tikzpicture")
        for forbidden in ("\\documentclass", "\\usetikzlibrary", "\\begin{document}", "\\usepackage"):
            if forbidden in text:
                fail(f"{part}: 不得出现 {forbidden}（由 preamble.tex 提供）")


def main() -> int:
    notes = sorted(NOTES.glob("*/*.md"))
    if not notes:
        fail("notes/ 下没有找到任何章节笔记")
    for note in notes:
        check_markdown(note)
        check_images(note)
    check_parts()

    if problems:
        print(f"发现 {len(problems)} 个问题：")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print(f"检查通过：{len(notes)} 篇笔记，图源与插图引用一致。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
