import os
import tempfile
import unittest
from pathlib import Path

from asmg.backend import load_env


class TestLoadEnv(unittest.TestCase):
    def test_only_allowlisted_and_shell_wins(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / ".env"
            f.write_text("# c\nexport OPENROUTER_API_KEY='k1'\nOTHER_SECRET=nope\n")
            os.environ.pop("OPENROUTER_API_KEY", None)
            os.environ.pop("OTHER_SECRET", None)
            load_env([f])
            self.assertEqual(os.environ["OPENROUTER_API_KEY"], "k1")
            self.assertNotIn("OTHER_SECRET", os.environ)
            f.write_text("OPENROUTER_API_KEY=k2\n")
            load_env([f])
            self.assertEqual(os.environ["OPENROUTER_API_KEY"], "k1")  # already set: not overwritten
            os.environ.pop("OPENROUTER_API_KEY")


if __name__ == "__main__":
    unittest.main()
