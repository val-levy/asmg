import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from asmg import backend, cli, home


class CliHomeKey(unittest.TestCase):
    def test_home_and_key_and_dispatch(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"ASMG_HOME": d}):
            os.environ.pop("OPENROUTER_API_KEY", None)
            self.assertEqual(home.logs_dir(), Path(d) / "logs")
            (Path(d) / "config.toml").write_text('api_key = "k123"\n')
            self.assertEqual(backend.api_key(), "k123")
            os.environ["OPENROUTER_API_KEY"] = "env"
            self.assertEqual(backend.api_key(), "env")
            with mock.patch("asmg.probe.main") as m:
                cli.main(["probe", "x", "--dry-run"])
            m.assert_called_once()
            import sys
            self.assertEqual(sys.argv[1:], ["x", "--dry-run"])


if __name__ == "__main__":
    unittest.main()
