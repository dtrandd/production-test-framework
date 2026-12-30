# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""Unit tests for the run artifacts bundled with a report."""

import base64
import io
import re
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from production_test_framework.reporting.artifacts import (
    ArtifactMode,
    Attachment,
    Bundle,
    bundle_artifacts,
    download_link_html,
    format_size,
)
from production_test_framework.reporting.formatting import ReportFormat
from production_test_framework.reporting.report import Reporter
from production_test_framework.reporting.report_plugin import ReportPlugin
from production_test_framework.reporting.workload import report_workload_result
from production_test_framework.workload.workload import WorkloadResult, WorkloadStatus


def build(attachments, name, directory):
    """bundle_artifacts, with the bundle's bytes read back and its temporary file removed."""
    built = bundle_artifacts(attachments, name, directory)
    if built is None:
        return None
    data = built.path.read_bytes()
    built.path.unlink()
    return SimpleNamespace(name=built.name, size=built.size, files=built.files, data=data)


def members(data: bytes) -> dict[str, bytes]:
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        return {member.name: tar.extractfile(member).read() for member in tar.getmembers() if member.isfile()}


@pytest.fixture
def run_dir(tmp_path):
    run = tmp_path / "run-1"
    (run / "aiperf_artifacts" / "logs").mkdir(parents=True)
    (run / "aiperf_artifacts" / "profile_export.jsonl").write_text("{}\n")
    (run / "aiperf_artifacts" / "logs" / "aiperf.log").write_text("log\n")
    (run / "traces").mkdir()
    (run / "traces" / "session.json").write_text("[]")
    (run / "benchmark_command.txt").write_text("aiperf profile\n")
    return run


class TestBundle:
    def test_bundles_a_directory_under_one_folder(self, tmp_path, run_dir):
        bundle = build([Attachment(run_dir)], "report-artifacts", tmp_path)
        assert bundle.name == "report-artifacts.tar.gz"
        assert bundle.files == 4
        assert set(members(bundle.data)) == {
            "report-artifacts/run-1/aiperf_artifacts/profile_export.jsonl",
            "report-artifacts/run-1/aiperf_artifacts/logs/aiperf.log",
            "report-artifacts/run-1/traces/session.json",
            "report-artifacts/run-1/benchmark_command.txt",
        }

    def test_leaves_out_excluded_top_level_entries(self, tmp_path, run_dir):
        bundle = build([Attachment(run_dir, exclude=("traces",))], "b", tmp_path)
        assert not any("/traces/" in name for name in members(bundle.data))
        assert bundle.files == 3

    def test_excludes_match_names_at_any_depth(self, tmp_path, run_dir):
        (run_dir / "aiperf_artifacts" / "inputs.json").write_text("{}")
        (run_dir / "aiperf_artifacts" / "profile_export_raw.jsonl").write_text("{}")
        bundle = build([Attachment(run_dir, exclude=("inputs.json", "*_raw.jsonl"))], "b", tmp_path)
        names = members(bundle.data)
        assert not any(name.endswith(("inputs.json", "_raw.jsonl")) for name in names)
        assert "b/run-1/aiperf_artifacts/profile_export.jsonl" in names

    def test_a_file_listed_twice_is_bundled_once(self, tmp_path, run_dir):
        command = run_dir / "benchmark_command.txt"
        bundle = build([Attachment(run_dir), Attachment(command)], "b", tmp_path)
        assert bundle.files == 4

    def test_files_of_the_same_name_are_kept_apart(self, tmp_path):
        for folder in ("a", "b"):
            (tmp_path / folder).mkdir()
            (tmp_path / folder / "server.log").write_text(folder)
        bundle = build(
            [Attachment(tmp_path / "a" / "server.log"), Attachment(tmp_path / "b" / "server.log")], "b", tmp_path
        )
        assert members(bundle.data) == {"b/server.log": b"a", "b/server.log.2": b"b"}

    def test_bundles_text_kept_in_memory(self, tmp_path):
        bundle = build([Attachment(Path("out.log"), text="hello")], "b", tmp_path)
        assert members(bundle.data) == {"b/out.log": b"hello"}

    def test_skips_symlinks(self, run_dir, tmp_path):
        (tmp_path / "secret").write_text("x")
        (run_dir / "link").symlink_to(tmp_path / "secret")
        assert "b/run-1/link" not in members(build([Attachment(run_dir)], "b", tmp_path).data)

    def test_none_without_files(self, tmp_path):
        assert build([Attachment(tmp_path / "missing")], "b", tmp_path) is None
        assert build([], "b", tmp_path) is None


class TestRobustness:
    def test_streams_to_a_temporary_file_in_the_directory(self, tmp_path, run_dir):
        built = bundle_artifacts([Attachment(run_dir)], "b", tmp_path)
        assert built.path.parent == tmp_path
        assert built.size == built.path.stat().st_size
        built.path.unlink()

    def test_a_file_that_changes_while_read_is_bundled_as_read(self, tmp_path, run_dir, monkeypatch):
        stat = tarfile.TarFile.gettarinfo

        def stale(self, *args, **kwargs):
            info = stat(self, *args, **kwargs)
            info.size += 100
            return info

        monkeypatch.setattr(tarfile.TarFile, "gettarinfo", stale)
        names = members(build([Attachment(run_dir)], "b", tmp_path).data)
        assert names["b/run-1/benchmark_command.txt"] == b"aiperf profile\n"
        assert len(names) == 4

    def test_an_unreadable_file_is_left_out_and_the_rest_kept(self, tmp_path, run_dir):
        secret = run_dir / "aiperf_artifacts" / "logs" / "aiperf.log"
        secret.chmod(0)
        try:
            names = members(build([Attachment(run_dir)], "b", tmp_path).data)
        finally:
            secret.chmod(0o644)
        assert "b/run-1/aiperf_artifacts/logs/aiperf.log" not in names
        assert len(names) == 3

    def test_a_failed_bundle_leaves_no_temporary_file(self, tmp_path, run_dir, monkeypatch):
        def full(*args, **kwargs):
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(tarfile.TarFile, "addfile", full)
        with pytest.raises(OSError):
            bundle_artifacts([Attachment(run_dir)], "b", tmp_path)
        assert list(tmp_path.glob(".b-*")) == []

    def test_the_bundle_does_not_take_in_itself(self, tmp_path, run_dir):
        names = members(build([Attachment(tmp_path)], "b", tmp_path).data)
        assert not any(name.endswith(".tar.gz") for name in names)


class TestLink:
    DATA = b"\x1f\x8b data"
    BUNDLE = Bundle("r-artifacts.tar.gz", Path("unused"), len(DATA), 3)

    def test_embedded_link_carries_the_bundle(self):
        markup = download_link_html(self.BUNDLE, self.DATA)
        assert "download='r-artifacts.tar.gz'" in markup
        assert "Download run artifacts (3 files" in markup
        data = re.search(r"id='artifacts-data'>([^<]+)<", markup).group(1)
        assert base64.b64decode(data) == self.DATA

    def test_linked_bundle_points_beside_the_report(self):
        markup = download_link_html(self.BUNDLE)
        assert "href='r-artifacts.tar.gz'" in markup
        assert "artifacts-data" not in markup

    @pytest.mark.parametrize(("size", "text"), [(512, "0.5 KB"), (3 * 1024 * 1024, "3.0 MB")])
    def test_format_size(self, size, text):
        assert format_size(size) == text


class TestReporter:
    def test_embeds_the_bundle_in_the_html(self, tmp_path, run_dir):
        reporter = Reporter(tmp_path / "report.html")
        reporter.attach_artifacts(run_dir)
        reporter.finish()
        page = reporter.path.read_text(encoding="utf-8")
        assert "id='artifacts-data'" in page
        assert page.index("artifacts-link") < page.index("</header>")
        assert not (tmp_path / "report-artifacts.tar.gz").exists()

    def test_file_mode_writes_the_bundle_beside_the_report(self, tmp_path, run_dir):
        reporter = Reporter(tmp_path / "report.html", artifacts="file")
        reporter.attach_artifacts(run_dir)
        reporter.finish()
        assert (tmp_path / "report-artifacts.tar.gz").is_file()
        page = reporter.path.read_text(encoding="utf-8")
        assert "href='report-artifacts.tar.gz'" in page
        assert "artifacts-data" not in page

    def test_an_oversize_bundle_is_written_beside_the_report(self, tmp_path, run_dir, monkeypatch):
        monkeypatch.setattr("production_test_framework.reporting.report.EMBED_LIMIT", 1)
        reporter = Reporter(tmp_path / "report.html")
        reporter.attach_artifacts(run_dir)
        reporter.finish()
        assert (tmp_path / "report-artifacts.tar.gz").is_file()
        assert "artifacts-data" not in reporter.path.read_text(encoding="utf-8")

    def test_finish_returns_the_bundle_only_when_too_large_to_embed(self, tmp_path, run_dir, monkeypatch):
        for mode in ("embed", "file"):
            reporter = Reporter(tmp_path / f"{mode}.html", artifacts=mode)
            reporter.attach_artifacts(run_dir)
            assert reporter.finish() is None
        monkeypatch.setattr("production_test_framework.reporting.report.EMBED_LIMIT", 1)
        reporter = Reporter(tmp_path / "report.html")
        reporter.attach_artifacts(run_dir)
        assert reporter.finish() == (tmp_path / "report-artifacts.tar.gz").resolve()

    def test_a_failed_bundle_still_writes_the_report(self, tmp_path, run_dir, monkeypatch, caplog):
        def full(*args, **kwargs):
            raise OSError(28, "No space left on device")

        monkeypatch.setattr("production_test_framework.reporting.report.bundle_artifacts", full)
        reporter = Reporter(tmp_path / "report.html")
        reporter.start_test("t.py::a")
        reporter.note("the last note")
        reporter.attach_artifacts(run_dir)
        assert reporter.finish() is None
        page = reporter.path.read_text(encoding="utf-8")
        assert "the last note" in page
        assert "artifacts-link" not in page
        assert "Could not bundle the run artifacts" in caplog.text

    @pytest.mark.parametrize("mode", ["embed", "file"])
    def test_finish_leaves_no_temporary_file(self, tmp_path, run_dir, mode):
        reporter = Reporter(tmp_path / "report.html", artifacts=mode)
        reporter.attach_artifacts(run_dir)
        reporter.finish()
        assert list(tmp_path.glob(".report-artifacts-*")) == []

    def test_none_mode_bundles_nothing(self, tmp_path, run_dir):
        reporter = Reporter(tmp_path / "report.html", artifacts=ArtifactMode.NONE)
        reporter.attach_artifacts(run_dir)
        reporter.finish()
        assert "artifacts-link" not in reporter.path.read_text(encoding="utf-8")
        assert list(tmp_path.glob("*.tar.gz")) == []

    def test_markdown_links_a_bundle_beside_it(self, tmp_path, run_dir):
        reporter = Reporter(tmp_path / "report.md", fmt=ReportFormat.MD)
        reporter.attach_artifacts(run_dir)
        reporter.finish()
        assert (tmp_path / "report-artifacts.tar.gz").is_file()
        assert "[Download run artifacts](report-artifacts.tar.gz) (4 files)" in reporter.path.read_text()

    def test_no_link_without_attachments(self, tmp_path):
        reporter = Reporter(tmp_path / "report.html")
        reporter.finish()
        assert "artifacts-link" not in reporter.path.read_text(encoding="utf-8")

    def test_attaching_the_same_path_twice_keeps_one(self, tmp_path, run_dir):
        reporter = Reporter(tmp_path / "report.html")
        reporter.attach_artifacts(run_dir)
        reporter.attach_artifacts(str(run_dir))
        assert len(reporter._attachments) == 1

    def test_exclude_reaches_the_bundle(self, tmp_path, run_dir):
        reporter = Reporter(tmp_path / "report.html", artifacts="file")
        reporter.attach_artifacts(run_dir, exclude=("traces",))
        reporter.finish()
        names = members((tmp_path / "report-artifacts.tar.gz").read_bytes())
        assert not any("/traces/" in name for name in names)


def test_a_command_workloads_output_is_bundled(tmp_path):
    reporter = Reporter(tmp_path / "report.html", artifacts="file")
    workload = SimpleNamespace(
        workload_name="Inferencex",
        command_result=SimpleNamespace(stdout='{"ok": 1}', stderr="warn"),
    )
    report_workload_result(reporter, workload, WorkloadResult(0.0, 1.0, None, WorkloadStatus.COMPLETED))
    reporter.finish()
    assert members((tmp_path / "report-artifacts.tar.gz").read_bytes()) == {
        "report-artifacts/Inferencex-stdout.log": b'{"ok": 1}',
        "report-artifacts/Inferencex-stderr.log": b"warn",
    }


class TestPlugin:
    @staticmethod
    def finish(reporter):
        lines = []
        writer = SimpleNamespace(line=lines.append)
        session = SimpleNamespace(config=SimpleNamespace(get_terminal_writer=lambda: writer))
        ReportPlugin(reporter).pytest_sessionfinish(session)
        return lines

    def test_says_where_an_oversize_bundle_is(self, tmp_path, run_dir, monkeypatch):
        monkeypatch.setattr("production_test_framework.reporting.report.EMBED_LIMIT", 1)
        monkeypatch.setattr("production_test_framework.reporting.report_plugin.socket.gethostname", lambda: "vela")
        reporter = Reporter(tmp_path / "report.html")
        reporter.attach_artifacts(run_dir)
        lines = self.finish(reporter)
        bundle = (tmp_path / "report-artifacts.tar.gz").resolve()
        assert lines[-1].endswith(f"embed limit, so they are not in the report: get them on vela at {bundle}")

    def test_quiet_about_an_embedded_bundle(self, tmp_path, run_dir):
        reporter = Reporter(tmp_path / "report.html")
        reporter.attach_artifacts(run_dir)
        lines = self.finish(reporter)
        assert len(lines) == 1
        assert lines[0].strip().startswith("HTML report:")
