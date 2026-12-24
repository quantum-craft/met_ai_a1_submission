"""Configure Kit's startup font atlas, including files opened later via Plant file."""
from contextlib import contextmanager
import os
from pathlib import Path
from tempfile import TemporaryDirectory


def system_font():
    fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    return next((fonts / name for name in ("msjhbd.ttc", "msjh.ttc", "msyh.ttc")
                 if (fonts / name).is_file()), None)


@contextmanager
def font_options():
    # A widget's font setting alone cannot add glyphs absent from the atlas.
    # Use the installed font, never copy it or require a network download.
    font = system_font()
    if font is None:
        yield []
        return
    with TemporaryDirectory(prefix="fabclash-font-") as temp:
        regions = Path(temp) / "regions.txt"
        ranges = ((0x3000, 0x3040), (0x4E00, 0xA000), (0xFF01, 0xFF61))
        regions.write_text("".join(chr(i) for lo, hi in ranges for i in range(lo, hi)), encoding="utf-8")
        yield [f"--/app/font/customFontPath={font.as_posix()}",
               f"--/app/font/customRegionFiles=[{regions.as_posix()}]"]
