import json
import logging
import os
import uuid
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from samgis_core.utilities import create_folders_if_not_exists


tmp = tempfile.gettempdir()
folders_map = {f"folder_{n}": str(Path(tmp) / uuid.uuid4().hex) for n in range(3)}
env_dict = {"FOLDERS_MAP": json.dumps(folders_map), **folders_map}


class TestCreateFoldersIfNotExists(unittest.TestCase):
    def test_stats_pathname(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            if not create_folders_if_not_exists.stats_pathname(tmp_dir):
                raise FileNotFoundError(f"temp folder not found: {tmp_dir}!")

    def test_create_folder_if_not_exists(self):
        tmp_subfolder = Path(tmp) / uuid.uuid4().hex
        create_folders_if_not_exists.create_folder_if_not_exists(tmp_subfolder)
        shutil.rmtree(tmp_subfolder)

    def test_create_folder_if_not_exists_error1(self):
        with self.assertRaises(OSError):
            create_folders_if_not_exists.create_folder_if_not_exists("/dev/null")

    def test_file_at_path_no_force(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            file_path = Path(tmp_dir) / "blockerfile"
            file_path.touch()
            with self.assertRaises(OSError) as ctx:
                create_folders_if_not_exists.create_folder_if_not_exists(file_path)
            self.assertIn("file exists at folder path", str(ctx.exception))

    def test_file_at_path_force_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            file_path = Path(tmp_dir) / "blockerfile"
            file_path.touch()
            create_folders_if_not_exists.create_folder_if_not_exists(
                file_path, force_cleanup=True
            )
            self.assertTrue(file_path.is_dir())

    def test_nonempty_dir_no_force(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            target = Path(tmp_dir) / "mydir"
            target.mkdir()
            (target / "somefile.txt").touch()
            with self.assertRaises(FileExistsError) as ctx:
                create_folders_if_not_exists.create_folder_if_not_exists(target)
            self.assertIn("non-empty directory", str(ctx.exception))

    def test_nonempty_dir_force_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            target = Path(tmp_dir) / "mydir"
            target.mkdir()
            (target / "somefile.txt").touch()
            create_folders_if_not_exists.create_folder_if_not_exists(
                target, force_cleanup=True
            )
            self.assertTrue(target.is_dir())
            self.assertEqual(list(target.iterdir()), [])

    def test_folders_creation_map_as_argument(self):
        create_folders_if_not_exists.folders_creation(folders_map)
        for folder_name, folder_path in folders_map.items():
            try:
                shutil.rmtree(folder_path)
            except Exception as ex:
                logging.error(
                    f"error on removing folder {folder_name} => {folder_path}: {ex}."
                )
                raise ex

    @mock.patch.dict(os.environ, env_dict)
    def test_folders_creation_map_as_env(self):
        create_folders_if_not_exists.folders_creation()
        for folder_name, folder_path in folders_map.items():
            try:
                shutil.rmtree(folder_path)
            except Exception as ex:
                logging.error(
                    f"error on removing folder {folder_name} => {folder_path}: {ex}."
                )
                raise ex

    def test_folders_creation_env_mismatch(self):
        created_folder = "/tmp/test_xyz_123"
        mismatch_env = {
            "FOLDERS_MAP": '{"TEST_VAR": "/tmp/test_xyz_123"}',
            "TEST_VAR": "/tmp/some_other_path",
        }
        try:
            with mock.patch.dict(os.environ, mismatch_env):
                with self.assertRaises(IOError) as ctx:
                    create_folders_if_not_exists.folders_creation()
            self.assertIn("wrong folder path", str(ctx.exception))
        finally:
            if Path(created_folder).exists():
                shutil.rmtree(created_folder)

    def test_folders_creation_skips_existing_nonempty_dir(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            target = Path(tmp_dir) / "existing"
            target.mkdir()
            (target / "somefile.txt").touch()
            fmap = {"EXISTING": str(target)}
            create_folders_if_not_exists.folders_creation(fmap)
            self.assertTrue(target.is_dir())
            self.assertIn("somefile.txt", [p.name for p in target.iterdir()])

    @mock.patch.dict(os.environ, {"FOLDERS_MAP": ""})
    def test_create_folder_if_not_exists_json_decode_error(self):
        with self.assertRaises(json.JSONDecodeError):
            create_folders_if_not_exists.folders_creation()

    def test_symlink_at_path_no_force_raises(self):
        """T10: Symlink at target path without force_cleanup raises OSError."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            target = Path(tmp_dir) / "mylink"
            os.symlink("/tmp", target)
            with self.assertRaises(OSError) as ctx:
                create_folders_if_not_exists.create_folder_if_not_exists(target)
            self.assertIn("file exists at folder path", str(ctx.exception))

    def test_symlink_at_path_force_cleanup(self):
        """T10b: Symlink at target path with force_cleanup → removed, dir created."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            target = Path(tmp_dir) / "mylink"
            os.symlink("/tmp", target)
            create_folders_if_not_exists.create_folder_if_not_exists(
                target, force_cleanup=True
            )
            self.assertTrue(target.is_dir())
            self.assertFalse(target.is_symlink())

    def test_folders_creation_none_no_env_raises_type_error(self):
        """T05: folders_creation() with no arg and no FOLDERS_MAP env → TypeError."""
        env = {k: v for k, v in os.environ.items() if k != "FOLDERS_MAP"}
        with mock.patch.dict(os.environ, env, clear=True):
            with self.assertRaises(TypeError) as ctx:
                create_folders_if_not_exists.folders_creation()
            self.assertIn("FOLDERS_MAP env var is not set", str(ctx.exception))
