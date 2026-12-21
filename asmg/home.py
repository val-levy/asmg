"""Where ASMG keeps its state. Never inside a probed repo."""
import os
from pathlib import Path


def asmg_home() -> Path:
    return Path(os.environ.get("ASMG_HOME") or Path.home() / ".asmg")


def ensure_home() -> Path:
    """Create the home 0700 (the DB, logs and match table hold message text): CLI paths must not leave it 0755."""
    h = asmg_home()
    h.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(h, 0o700)
    return h


def library_dir() -> Path:
    return asmg_home() / "library"


def db_path() -> Path:
    return asmg_home() / "asmg.db"


def logs_dir() -> Path:
    return asmg_home() / "logs"


def config_path() -> Path:
    return asmg_home() / "config.toml"
