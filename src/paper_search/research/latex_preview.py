"""Render a single TeX file offline in a disposable macOS sandbox."""

import re
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

_slot = Lock()
_profile = """
(version 1)
(deny default)
(import "system.sb")
(allow process-exec (literal (param "TOOL")))
(allow sysctl-read)
(allow file-read* (literal (param "TOOL")) (subpath (param "CACHE"))
  (subpath "/System") (subpath "/usr/lib") (subpath "/usr/share") (subpath "/Library/Fonts")
  (literal "/dev/null") (literal "/dev/random") (literal "/dev/urandom"))
(allow file-read* file-write* (subpath (param "WORK")))
(allow file-write* (literal "/dev/null"))
(allow mach-lookup (global-name "com.apple.FontObjectsServer") (global-name "com.apple.FontServer")
  (global-name "com.apple.fonts"))
"""


def compile_tex(tex: str) -> bytes:
    sandbox = Path("/usr/bin/sandbox-exec")
    binary = (Path(sys._MEIPASS) / "tectonic" / "tectonic" if getattr(sys, "frozen", False)
              else Path(shutil.which("tectonic") or ""))
    if sys.platform != "darwin" or not sandbox.is_file() or not binary.is_file():
        raise OSError("本机未配备 Tectonic 离线预览环境，可继续编辑并下载 .tex。")
    if not _slot.acquire(blocking=False):
        raise OSError("正在编译另一份稿件，请稍后重试。")
    try:
        with TemporaryDirectory(prefix="scholarowl-tex-") as tmp:
            work = Path(tmp).resolve()
            tool = str(binary.resolve())
            home = Path.home()
            cache = home / "Library/Caches/TectonicProject.Tectonic"
            (work / "main.tex").write_text(tex, encoding="utf-8")
            args = [
                str(sandbox), "-D", f"TOOL={tool}", "-D", f"WORK={work}", "-D", f"CACHE={cache}",
                "-p", _profile, tool, "--untrusted", "--only-cached", "--reruns", "1", "main.tex",
            ]
            with (work / "compiler.log").open("w+b") as log:
                process = subprocess.run(
                    args, cwd=work, env={"HOME": str(home), "TMPDIR": str(work), "PATH": "/usr/bin:/bin"},
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, timeout=20,
                )
                pdf = work / "main.pdf"
                if process.returncode or not pdf.is_file():
                    log.seek(0)
                    error = log.read(65536).decode(errors="replace")
                    location = re.search(r"error: main\.tex:(\d+): (.+)", error)
                    if location:
                        raise ValueError(f"第 {location[1]} 行 · {location[2][:160]}")
                    raise ValueError("无法生成 PDF，请检查 LaTeX 语法和本机离线宏包。")
                if pdf.is_symlink() or pdf.stat().st_size > 20 * 1024 * 1024:
                    raise ValueError("稿件超过 20 MB 预览限制。")
                return pdf.read_bytes()
    except subprocess.TimeoutExpired as exc:
        raise ValueError("编译超过 20 秒，请检查循环或过长的内容。") from exc
    finally:
        _slot.release()
