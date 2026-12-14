# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
"""
The files a run left behind, bundled as one ``.tar.gz`` for its report: embedded in the HTML so
the report alone carries them, or, past :data:`EMBED_LIMIT`, written beside it.
"""

import base64
import html
import io
import os
import shutil
import tarfile
import tempfile
import time
from dataclasses import dataclass
from enum import StrEnum
from fnmatch import fnmatch
from pathlib import Path

__all__ = [
    "EMBED_LIMIT",
    "ArtifactMode",
    "Attachment",
    "Bundle",
    "bundle_artifacts",
    "download_link_html",
    "format_size",
]

#: The largest bundle embedded in an HTML report, a third larger once base64-encoded; it keeps
#: the report within Qase's and Slack's upload limits. A larger bundle is written beside it.
EMBED_LIMIT = 16 * 1024 * 1024
#: How much of a file is copied in memory, before spilling to disk, as it is snapshotted for the bundle.
SPOOL_LIMIT = 8 * 1024 * 1024


class ArtifactMode(StrEnum):
    EMBED = "embed"
    FILE = "file"
    NONE = "none"


@dataclass(frozen=True)
class Attachment:
    """
    A file or directory to bundle, less the files and folders anywhere in a directory whose name
    matches a glob in *exclude*; or, with *text*, a file of that text bundled as *path*'s name.
    """

    path: Path
    exclude: tuple[str, ...] = ()
    text: str | None = None


@dataclass(frozen=True)
class Bundle:
    """A built bundle: its name, the temporary file holding it, its size, and how many files it holds."""

    name: str
    path: Path
    size: int
    files: int


def format_size(size: int) -> str:
    """*size* bytes as KB or MB, one decimal place."""
    if size < 1024 * 1024:
        return f"{size / 1024:,.1f} KB"
    return f"{size / 1024 / 1024:,.1f} MB"


def _members(attachment: Attachment) -> list[tuple[Path, str]]:
    path = attachment.path
    if attachment.text is not None:
        return [(path, path.name)]
    if path.is_file():
        return [(path, path.name)]
    if not path.is_dir():
        return []
    found = []
    for child in sorted(path.rglob("*")):
        relative = child.relative_to(path)
        excluded = any(fnmatch(part, pattern) for part in relative.parts for pattern in attachment.exclude)
        if child.is_file() and not child.is_symlink() and not excluded:
            found.append((child, f"{path.name}/{relative.as_posix()}"))
    return found


def _add_file(tar: tarfile.TarFile, path: Path, arcname: str) -> bool:
    """
    Add *path* to *tar* as *arcname*, copied first so its member holds exactly what was read: a file
    that changes meanwhile cannot leave a member shorter than its header says. False when it
    cannot be read, before anything is written.
    """
    with tempfile.SpooledTemporaryFile(SPOOL_LIMIT) as copy:
        try:
            with path.open("rb") as source:
                info = tar.gettarinfo(fileobj=source, arcname=arcname)
                shutil.copyfileobj(source, copy)
        except OSError:
            return False
        info.size = copy.tell()
        copy.seek(0)
        tar.addfile(info, copy)
    return True


def _add_text(tar: tarfile.TarFile, text: str, arcname: str) -> None:
    data = text.encode("utf-8")
    info = tarfile.TarInfo(arcname)
    info.size = len(data)
    info.mode = 0o644
    info.mtime = int(time.time())
    tar.addfile(info, io.BytesIO(data))


def bundle_artifacts(attachments: list[Attachment], name: str, directory: Path) -> Bundle | None:
    """
    *attachments* as a gzipped tar under one ``name/`` folder, each directory as a folder of its
    own name, streamed to a temporary file in *directory*; None when they hold no file. A file
    listed twice, or inside a listed directory, is bundled once; one that cannot be read is left out.
    """
    handle, temporary = tempfile.mkstemp(prefix=f".{name}-", suffix=".tar.gz", dir=directory)
    os.close(handle)
    path = Path(temporary)
    seen = {path.resolve()}
    names: set[str] = set()
    files = 0
    try:
        with tarfile.open(path, mode="w:gz") as tar:
            for attachment in attachments:
                for source, arcname in _members(attachment):
                    if attachment.text is None:
                        resolved = source.resolve()
                        if resolved in seen:
                            continue
                        seen.add(resolved)
                    unique, suffix = arcname, 1
                    while unique in names:
                        suffix += 1
                        unique = f"{arcname}.{suffix}"
                    if attachment.text is not None:
                        _add_text(tar, attachment.text, f"{name}/{unique}")
                    elif not _add_file(tar, source, f"{name}/{unique}"):
                        continue
                    names.add(unique)
                    files += 1
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    if not files:
        path.unlink()
        return None
    return Bundle(f"{name}.tar.gz", path, path.stat().st_size, files)


_DOWNLOAD_SCRIPT = (
    "document.getElementById('artifacts-link').addEventListener('click',function(e){"
    "e.preventDefault();var b=atob(document.getElementById('artifacts-data').textContent.trim());"
    "var a=new Uint8Array(b.length);for(var i=0;i<b.length;i++)a[i]=b.charCodeAt(i);"
    "var u=URL.createObjectURL(new Blob([a],{type:'application/gzip'}));var l=document.createElement('a');"
    "l.href=u;l.download=this.getAttribute('download');document.body.appendChild(l);l.click();"
    "setTimeout(function(){URL.revokeObjectURL(u);l.remove();},1000);});"
)


def download_link_html(bundle: Bundle, data: bytes | None = None) -> str:
    """
    The masthead link that downloads *bundle*: from the page itself when given its *data*, else
    from the file of its name beside the report.
    """
    label = f"Download run artifacts ({bundle.files} files, {format_size(bundle.size)})"
    name = html.escape(bundle.name)
    if data is None:
        return f"<a class='artifacts' href='{name}' download='{name}'>{html.escape(label)}</a>"
    encoded = base64.b64encode(data).decode("ascii")
    return (
        f"<a class='artifacts' id='artifacts-link' href='#' download='{name}'>{html.escape(label)}</a>"
        f"<script type='application/octet-stream' id='artifacts-data'>{encoded}</script>"
        f"<script>{_DOWNLOAD_SCRIPT}</script>"
    )
