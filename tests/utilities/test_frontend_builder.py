import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pytest

from samgis_core import app_logger
from samgis_core.utilities import frontend_builder
from tests import TEST_ROOT_FOLDER


static_folder = TEST_ROOT_FOLDER / "static"
static_css_path = str(static_folder / "src" / "input.css")
home = os.getenv("HOME")
tmp = Path(tempfile.gettempdir())
nvm_dir_mocked = tmp / ".nvm"
node_dir_parent_mocked = nvm_dir_mocked / "versions" / "node"
node_dir_mocked = node_dir_parent_mocked / "v22.12.0"
node_dir_mocked_bin = node_dir_mocked / "bin"


class TestGetNodeDirFolder(unittest.TestCase):
    def setUp(self):
        node_dir_mocked_bin.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        node_dir_mocked_bin.rmdir()
        node_dir_mocked.rmdir()
        node_dir_parent_mocked.rmdir()
        (nvm_dir_mocked / "versions").rmdir()
        nvm_dir_mocked.rmdir()

    @mock.patch.dict(os.environ, {"NODE_DIR": str(node_dir_mocked)})
    def test_get_installed_node_dir_ok(self):
        node_dir = frontend_builder.get_installed_node()
        app_logger.info(f"node_dir with NODE_DIR:{node_dir}.")
        if str(node_dir) != str(node_dir_mocked_bin):
            raise ValueError(
                f"wrong node folders: get_installed_node '{node_dir}' vs mocked '{node_dir_mocked_bin}' #"
            )

    @mock.patch.dict(
        os.environ, {"NODE_DIR_PARENT": str(node_dir_parent_mocked), "NODE_DIR": ""}
    )
    def test_get_installed_node_dir_parent_ok(self):
        node_dir = frontend_builder.get_installed_node()
        app_logger.info(f"node_dir with NODE_DIR_PARENT:{node_dir}.")
        if str(node_dir) != str(node_dir_mocked_bin):
            raise ValueError(
                f"wrong node folders: get_installed_node '{node_dir}' vs mocked '{node_dir_mocked_bin}' #"
            )

    @mock.patch.dict(os.environ, {"NODE_DIR_PARENT": "", "NODE_DIR": ""})
    def test_get_installed_node_no_env(self):
        with self.assertRaises(ValueError):
            try:
                frontend_builder.get_installed_node()
            except ValueError as ve:
                if "NODE_DIR_PARENT/NODE_DIR env variable not found." not in str(ve):
                    raise AssertionError(
                        "ValueError exception hasn't the right message!"
                    )
                raise ve


class TestGetPathWithNodeDir(unittest.TestCase):
    def setUp(self):
        node_dir_mocked_bin.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        node_dir_mocked_bin.rmdir()
        node_dir_mocked.rmdir()
        node_dir_parent_mocked.rmdir()
        (nvm_dir_mocked / "versions").rmdir()
        nvm_dir_mocked.rmdir()

    @mock.patch.dict(os.environ, {"PATH": "", "NODE_DIR": str(node_dir_mocked)})
    def test_get_path_with_node_dir_path_none(self):
        path = frontend_builder.get_path_with_node_dir()
        if f"{node_dir_mocked_bin}:" != path:
            raise ValueError(f"wrong folders: {node_dir_mocked_bin} not in {path} #")

    @mock.patch.dict(os.environ, {"PATH": "/bin:", "NODE_DIR": str(node_dir_mocked)})
    def test_get_path_with_node_dir_path_no_node(self):
        path = frontend_builder.get_path_with_node_dir()
        if f"{node_dir_mocked_bin}:/bin:" != path:
            raise ValueError(
                f"wrong folders: {node_dir_mocked_bin}:/bin: not in {path} #"
            )

    @mock.patch.dict(
        os.environ,
        {"PATH": f"{node_dir_mocked_bin}:/bin:", "NODE_DIR": str(node_dir_mocked)},
    )
    def test_get_path_with_node_dir_path_no_node__node_dir_mocked_bin_bin(self):
        path = frontend_builder.get_path_with_node_dir()
        app_logger.info(f"PATH '{path}'.")
        if f"{node_dir_mocked_bin}:/bin:" != path:
            raise ValueError(
                f"wrong folders: {node_dir_mocked_bin}:/bin: not in {path} #"
            )


class TestGetInstalledNodeEdgeCases(unittest.TestCase):
    """T06, T07: Error paths for get_installed_node."""

    def test_empty_node_dir_parent_raises(self):
        """T06: NODE_DIR_PARENT exists but has no subdirs."""
        with tempfile.TemporaryDirectory() as empty_parent:
            with mock.patch.dict(
                os.environ, {"NODE_DIR": "", "NODE_DIR_PARENT": empty_parent}
            ):
                with self.assertRaises(FileNotFoundError) as ctx:
                    frontend_builder.get_installed_node()
                self.assertIn("no node folders found", str(ctx.exception))

    def test_node_dir_without_bin_raises(self):
        """T07: NODE_DIR exists but has no bin/ subdir."""
        with tempfile.TemporaryDirectory() as node_dir_no_bin:
            with mock.patch.dict(os.environ, {"NODE_DIR": node_dir_no_bin}):
                with self.assertRaises(FileNotFoundError) as ctx:
                    frontend_builder.get_installed_node()
                self.assertIn("node's bin not found", str(ctx.exception))

    def test_node_dir_parent_is_file_raises_file_not_found(self):
        """T09: NODE_DIR_PARENT points to a file (not a dir) → FileNotFoundError."""
        with tempfile.NamedTemporaryFile() as tmp_file:
            with mock.patch.dict(
                os.environ,
                {"NODE_DIR": "", "NODE_DIR_PARENT": tmp_file.name},
            ):
                with self.assertRaises(FileNotFoundError) as ctx:
                    frontend_builder.get_installed_node()
                self.assertIn("node_dir_parent not found", str(ctx.exception))


class TestRunCommandError(unittest.TestCase):
    """T08: run_command CalledProcessError propagation."""

    def test_failing_command_raises(self):
        import subprocess

        with self.assertRaises(subprocess.CalledProcessError):
            frontend_builder.run_command(["false"])


class TestAssertEnvs(unittest.TestCase):
    """T09: assert_envs with empty string."""

    def test_empty_string_raises(self):
        with self.assertRaises(EnvironmentError):
            frontend_builder.assert_envs(["valid_value", ""])

    def test_all_valid_passes(self):
        frontend_builder.assert_envs(["a", "b", "c"])


class TestReadStdOutErr(unittest.TestCase):
    """T01, T02: read_std_out_err behaviour."""

    def test_multiline_output_no_crash(self):
        """T01: multiline stdout string does not raise."""
        frontend_builder.read_std_out_err(
            "line1\nline2\nline3", "stdout", ["echo", "test"]
        )

    def test_empty_string_no_crash(self):
        """T02: empty string does not raise."""
        frontend_builder.read_std_out_err("", "stdout", ["cmd"])

    def test_none_raises_attribute_error(self):
        """T01 counter-input: None raises AttributeError."""
        with self.assertRaises(AttributeError):
            frontend_builder.read_std_out_err(None, "stdout", ["cmd"])  # type: ignore[arg-type]


class TestRunCommandSuccess(unittest.TestCase):
    """T03, T04: run_command success path and env forwarding."""

    def test_success_path_calls_subprocess(self):
        """T03: subprocess.run is called and no exception raised on returncode 0."""
        completed = subprocess.CompletedProcess(
            args=["echo", "test"], returncode=0, stdout="ok\n", stderr=""
        )
        with mock.patch("subprocess.run", return_value=completed) as mock_run:
            frontend_builder.run_command(["echo", "test"])
            mock_run.assert_called_once()

    def test_env_param_forwarded_to_subprocess(self):
        """T04: custom env dict is passed through to subprocess.run."""
        completed = subprocess.CompletedProcess(
            args=["cmd"], returncode=0, stdout="", stderr=""
        )
        env_dict = {"KEY": "VAL"}
        with mock.patch("subprocess.run", return_value=completed) as mock_run:
            frontend_builder.run_command(["cmd"], env=env_dict)
            _, kwargs = mock_run.call_args
            self.assertEqual(kwargs["env"], env_dict)


class TestBuildFrontend(unittest.TestCase):
    """T05, T06, T07, T08: build_frontend behaviour."""

    def test_force_build_true_calls_run_command_and_returns_true(self):
        """T05: force_build=True runs all commands and returns True."""
        with (
            mock.patch.object(frontend_builder, "run_command") as mock_cmd,
            mock.patch("os.chdir"),
            mock.patch("os.getcwd", return_value="/fake"),
        ):
            result = frontend_builder.build_frontend(
                project_root_folder="/fake/root",
                input_css_path="/fake/input.css",
                force_build=True,
            )
        self.assertTrue(result)
        self.assertEqual(mock_cmd.call_count, 8)

    def test_skip_when_dist_files_exist_returns_false(self):
        """T06: both dist files exist + force_build=False → returns False, no run_command."""
        with (
            mock.patch.object(frontend_builder, "run_command") as mock_cmd,
            mock.patch.object(Path, "is_file", return_value=True),
        ):
            result = frontend_builder.build_frontend(
                project_root_folder="/fake/root",
                input_css_path="/fake/input.css",
                force_build=False,
            )
        self.assertFalse(result)
        mock_cmd.assert_not_called()

    def test_subprocess_failure_propagates(self):
        """T07: CalledProcessError raised on 4th run_command call propagates."""
        call_count = {"n": 0}

        def side_effect(*args, **kwargs):
            call_count["n"] += 1
            if call_count["n"] == 4:
                raise subprocess.CalledProcessError(1, args[0])

        with (
            mock.patch.object(frontend_builder, "run_command", side_effect=side_effect),
            mock.patch("os.chdir"),
            mock.patch("os.getcwd", return_value="/fake"),
        ):
            with self.assertRaises(subprocess.CalledProcessError):
                frontend_builder.build_frontend(
                    project_root_folder="/fake/root",
                    input_css_path="/fake/input.css",
                    force_build=True,
                )

    def test_empty_project_root_raises_environment_error(self):
        """T08: empty project_root_folder → EnvironmentError."""
        with self.assertRaises(EnvironmentError):
            frontend_builder.build_frontend(
                project_root_folder="",
                input_css_path="some.css",
            )


@pytest.mark.integration
class TestFrontendBuilder(unittest.TestCase):
    def test_frontend_builder(self):
        import shutil

        static_dist_folder = static_folder / "dist"
        if not frontend_builder.build_frontend(
            project_root_folder=TEST_ROOT_FOLDER,
            input_css_path=static_css_path,
            output_dist_folder=static_dist_folder,
            force_build=True,
        ):
            raise ValueError("Frontend build failed/1")
        if not static_dist_folder.is_dir():
            raise FileNotFoundError(
                f"static_dist_folder folder not found: {static_dist_folder} #"
            )
        index_html = static_dist_folder / "index.html"
        output_css = static_dist_folder / "output.css"
        if not index_html.is_file():
            raise ValueError(f"missing file: {index_html} #")
        if not output_css.is_file():
            raise ValueError(f"missing file: {output_css} #")
        with open(index_html, "r") as html_src:
            html_body = html_src.read()
            if not (
                "html" in html_body and "head" in html_body and "body" in html_body
            ):
                raise ValueError("Wrong frontend build: index html malfolded!")
        if output_css.stat().st_size < 1:
            raise IOError("empty output_css file")
        if frontend_builder.build_frontend(
            project_root_folder=TEST_ROOT_FOLDER,
            input_css_path=static_css_path,
            output_dist_folder=static_dist_folder,
        ):
            raise ValueError("wrong frontend build/2")
        if frontend_builder.build_frontend(
            project_root_folder=TEST_ROOT_FOLDER,
            input_css_path=static_css_path,
            output_dist_folder=static_dist_folder,
            force_build=False,
        ):
            raise ValueError("wrong frontend build/3")
        shutil.rmtree(static_dist_folder, ignore_errors=False)


if __name__ == "__main__":
    unittest.main()
    print("all ok!")
