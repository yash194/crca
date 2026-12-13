from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
import unittest
from unittest.mock import patch

from crca.smac_runtime import local_smac


class SmacRuntimeTests(unittest.TestCase):
    def test_empty_git_submodule_reports_how_to_initialize(self):
        with TemporaryDirectory() as directory:
            checkout = Path(directory) / "smacv2"
            checkout.mkdir()
            with patch("crca.smac_runtime.SMAC_ROOT", checkout):
                with self.assertRaisesRegex(FileNotFoundError, "git submodule update --init"):
                    local_smac()

    def test_preimported_namespace_has_clear_error(self):
        with patch.dict("sys.modules", {"smacv2": ModuleType("smacv2")}):
            with self.assertRaisesRegex(RuntimeError, "found a namespace package"):
                local_smac()
