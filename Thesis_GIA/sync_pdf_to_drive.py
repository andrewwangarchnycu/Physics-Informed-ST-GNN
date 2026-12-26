"""
sync_pdf_to_drive.py
獨立監控程式：main.pdf 每次更新（LaTeX 重新編譯）時，自動複製一份到
Google Drive 資料夾，供指導教授取用最新版本。

用法：
    python sync_pdf_to_drive.py
    （持續執行，Ctrl+C 結束）

原理：輪詢 main.pdf 的 mtime + size，偵測到變動後等待檔案大小穩定
（避免抓到 LaTeX 正在寫入一半的檔案）才複製，並改名為指定檔名。
"""
from __future__ import annotations
import shutil
import time
from pathlib import Path

SRC_PDF   = Path(__file__).resolve().parent / "main.pdf"
DEST_DIR  = Path(r"G:\My Drive\02_Thesis 2026 Summer\Draft for teachers")
DEST_NAME = "王誠安碩士論文最新版.pdf"

POLL_INTERVAL_SEC   = 2.0   # 多久檢查一次 main.pdf 是否變動
STABLE_CHECKS       = 2     # 檔案大小需連續幾次輪詢不變才視為寫入完成


def _wait_until_stable(path: Path) -> int:
    """回傳穩定後的檔案大小；輪詢直到連續 STABLE_CHECKS 次大小相同。"""
    last_size = -1
    stable_count = 0
    while stable_count < STABLE_CHECKS:
        time.sleep(POLL_INTERVAL_SEC)
        try:
            size = path.stat().st_size
        except FileNotFoundError:
            stable_count = 0
            continue
        if size == last_size:
            stable_count += 1
        else:
            stable_count = 0
        last_size = size
    return last_size


def main() -> None:
    if not SRC_PDF.exists():
        raise SystemExit(f"找不到來源檔案: {SRC_PDF}")

    DEST_DIR.mkdir(parents=True, exist_ok=True)
    dest_path = DEST_DIR / DEST_NAME

    print(f"[監控中] {SRC_PDF}")
    print(f"[目標]   {dest_path}")

    last_mtime = None
    while True:
        try:
            mtime = SRC_PDF.stat().st_mtime
        except FileNotFoundError:
            time.sleep(POLL_INTERVAL_SEC)
            continue

        if last_mtime is None:
            last_mtime = mtime  # 開機時不重複複製已存在的舊版本

        if mtime != last_mtime:
            ts = time.strftime("%Y-%m-%d %H:%M:%S")
            print(f"[{ts}] 偵測到 main.pdf 更新，等待寫入穩定…")
            _wait_until_stable(SRC_PDF)
            try:
                shutil.copy2(SRC_PDF, dest_path)
                print(f"[{ts}] 已同步 → {dest_path}")
            except Exception as e:
                print(f"[{ts}] 複製失敗: {e}")
            last_mtime = SRC_PDF.stat().st_mtime

        time.sleep(POLL_INTERVAL_SEC)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n已停止監控。")
