"""Resolve the workspace SMACv2 package and its StarCraft II runtime."""

from contextlib import contextmanager
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SMAC_ROOT = ROOT / "smacv2"


def local_smac():
    package_dir = SMAC_ROOT / "smacv2"
    if not (package_dir / "__init__.py").is_file():
        raise FileNotFoundError(
            f"SMACv2 source is missing at {package_dir}. From the CRCA root, "
            "run 'git submodule update --init -- smacv2'."
        )
    if str(SMAC_ROOT) not in sys.path:
        sys.path.insert(0, str(SMAC_ROOT))
    import smacv2

    source = getattr(smacv2, "__file__", None)
    if source is None or Path(source).resolve().parent != package_dir.resolve():
        raise RuntimeError(
            f"Expected the workspace SMACv2 checkout at {package_dir}, "
            f"found {source or 'a namespace package'}. Start a fresh Python process from the CRCA root."
        )
    from smacv2.env import StarCraftCapabilityEnvWrapper
    return StarCraftCapabilityEnvWrapper


class SmacRuntime:
    def __init__(self, env_args, requested_map=None):
        self.wrapper = local_smac()
        from pysc2 import maps, run_configs

        self.run_configs = run_configs
        self.version = env_args.get("game_version")
        run_config = run_configs.get(version=self.version)
        self.map_name = maps.get(env_args["map_name"]).path
        if run_config.data_dir is None:
            raise ValueError("PySC2 did not resolve a StarCraft II data directory. Set SC2PATH to the game installation.")
        data_dir = Path(run_config.data_dir)
        candidates = [
            data_dir / "Maps" / self.map_name,
            data_dir / "SC2Data" / "Maps" / self.map_name,
            SMAC_ROOT / "smacv2/env/starcraft2/maps" / self.map_name,
        ]
        if requested_map is not None:
            candidates = [Path(requested_map).expanduser()]
        self.map_file = next((path.resolve() for path in candidates if path.is_file()), None)
        if self.map_file is None:
            raise FileNotFoundError(f"Could not find {self.map_name} in {candidates}")
        self._map_bytes = self.map_file.read_bytes()
        commit = subprocess.run(
            ["git", "-C", str(SMAC_ROOT), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=False,
        )
        packages = {}
        for name in ("numpy", "PySC2", "protobuf", "s2clientprotocol", "pygame", "absl-py"):
            try:
                packages[name] = version(name)
            except PackageNotFoundError:
                packages[name] = None
        self.metadata = {
            "smacv2_commit": commit.stdout.strip() or None,
            "smacv2_path": str(SMAC_ROOT),
            "sc2_data_dir": str(data_dir),
            "sc2_version": run_config.version._asdict(),
            "map_path": str(self.map_file),
            "map_sha256": sha256(self._map_bytes).hexdigest(),
            "python": sys.version.split()[0],
            "packages": packages,
        }

    @contextmanager
    def map_source(self):
        """Supply map bytes under the native map name for a synchronous SMAC call."""
        original_get = self.run_configs.get

        def get_with_map(*args, **kwargs):
            config = original_get(*args, **kwargs)
            original_map_data = config.map_data

            def map_data(name, players=None):
                if name == self.map_name:
                    return self._map_bytes
                return original_map_data(name, players)

            config.map_data = map_data
            return config

        with patch.object(self.run_configs, "get", get_with_map):
            yield
