"""Record screenshots of your own WePoker window while you play (Windows only).

Used to build the screen reader for WePoker's web table, which is drawn on a
canvas and has no readable page structure. It only takes screenshots of the
Chrome window whose title contains "WePoker" (what you already see on your
screen); it does not touch the game, the browser, or the network.

    python scripts/wepoker_record.py --out frames --every 1.0

Stop with Ctrl+C. Needs ``mss`` and ``Pillow``.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wt
import time
from datetime import datetime
from pathlib import Path

import mss
from PIL import Image, ImageChops

user32 = ctypes.windll.user32


def _dpi_aware() -> None:
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        user32.SetProcessDPIAware()


def find_window(needle: str) -> int | None:
    found: list[int] = []

    @ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    def cb(hwnd, _):
        if user32.IsWindowVisible(hwnd) and not user32.IsIconic(hwnd):
            n = user32.GetWindowTextLengthW(hwnd)
            buf = ctypes.create_unicode_buffer(n + 1)
            user32.GetWindowTextW(hwnd, buf, n + 1)
            if needle.lower() in buf.value.lower():
                found.append(hwnd)
        return True

    user32.EnumWindows(cb, 0)
    return found[0] if found else None


def client_box(hwnd: int) -> dict | None:
    r = wt.RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(r)):
        return None
    pt = wt.POINT(0, 0)
    user32.ClientToScreen(hwnd, ctypes.byref(pt))
    if r.right < 200 or r.bottom < 200:
        return None
    return {"left": pt.x, "top": pt.y, "width": r.right, "height": r.bottom}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="frames")
    ap.add_argument("--every", type=float, default=1.0, help="seconds between shots")
    ap.add_argument("--title", default="WePoker", help="part of the window title")
    ap.add_argument("--max", type=int, default=5000, help="stop after this many saved frames")
    args = ap.parse_args()

    _dpi_aware()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    saved, last, warned = 0, None, False
    print(f"录屏中：每 {args.every}s 截一次标题含 “{args.title}” 的窗口，存到 {out.resolve()}，Ctrl+C 停止。")
    with mss.mss() as sct:
        while saved < args.max:
            t0 = time.time()
            hwnd = find_window(args.title)
            box = client_box(hwnd) if hwnd else None
            if box is None:
                if not warned:
                    print("没找到 WePoker 窗口（要让 WePoker 标签页在前台，窗口别最小化）……")
                    warned = True
            else:
                warned = False
                shot = sct.grab(box)
                img = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
                small = img.resize((160, 160))
                if last is None or ImageChops.difference(small, last).getbbox() is not None:
                    name = datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3] + ".jpg"
                    img.save(out / name, quality=88)
                    saved += 1
                    last = small
                    if saved % 50 == 0:
                        print(f"已存 {saved} 张")
            time.sleep(max(0.0, args.every - (time.time() - t0)))
    print(f"到上限 {args.max} 张，停止。")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("已停止。")
