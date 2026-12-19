"""命令行入口，直接在项目根目录运行。"""

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
    from residual_factor.cli import main

    main()
