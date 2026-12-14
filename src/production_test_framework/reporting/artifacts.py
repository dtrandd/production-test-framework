# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
"""
The files a run left behind, bundled as one ``.tar.gz`` for its report: embedded in the HTML so
the report alone carries them, or, past :data:`EMBED_LIMIT`, written beside it.
"""

import base64
import html
import io
import tarfile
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
    """A built bundle: its name, its gzipped bytes, and how many files it holds."""

    name: str
    data: bytes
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


def bundle_artifacts(attachments: list[Attachment], name: str) -> Bundle | None:
    """
    *attachments* as a gzipped tar under one ``name/`` folder, each directory as a folder of its
    own name; None when they hold no file. A file listed twice, or inside a listed directory, is
    bundled once.
    """
    seen: set[Path] = set()
    names: set[str] = set()
    buffer = io.BytesIO()
    files = 0
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for attachment in attachments:
            for path, arcname in _members(attachment):
                resolved = path.resolve()
                if attachment.text is None:
                    if resolved in seen:
                        continue
                    seen.add(resolved)
                unique, suffix = arcname, 1
                while unique in names:
                    suffix += 1
                    unique = f"{arcname}.{suffix}"
                names.add(unique)
                try:
                    if attachment.text is None:
                        tar.add(path, arcname=f"{name}/{unique}", recursive=False)
                    else:
                        data = attachment.text.encode("utf-8")
                        info = tarfile.TarInfo(f"{name}/{unique}")
                        info.size = len(data)
                        info.mode = 0o644
                        info.mtime = int(time.time())
                        tar.addfile(info, io.BytesIO(data))
                except OSError:
                    continue
                files += 1
    return Bundle(f"{name}.tar.gz", buffer.getvalue(), files) if files else None


_DOWNLOAD_SCRIPT = (
    "document.getElementById('artifacts-link').addEventListener('click',function(e){"
    "e.preventDefault();var b=atob(document.getElementById('artifacts-data').textContent.trim());"
    "var a=new Uint8Array(b.length);for(var i=0;i<b.length;i++)a[i]=b.charCodeAt(i);"
    "var u=URL.createObjectURL(new Blob([a],{type:'application/gzip'}));var l=document.createElement('a');"
    "l.href=u;l.download=this.getAttribute('download');document.body.appendChild(l);l.click();"
    "setTimeout(function(){URL.revokeObjectURL(u);l.remove();},1000);});"
)


def download_link_html(bundle: Bundle, embedded: bool) -> str:
    """The masthead link that downloads *bundle*: from the page itself when *embedded*, else beside it."""
    label = f"Download run artifacts ({bundle.files} files, {format_size(len(bundle.data))})"
    name = html.escape(bundle.name)
    if not embedded:
        return f"<a class='artifacts' href='{name}' download='{name}'>{html.escape(label)}</a>"
    data = base64.b64encode(bundle.data).decode("ascii")
    return (
        f"<a class='artifacts' id='artifacts-link' href='#' download='{name}'>{html.escape(label)}</a>"
        f"<script type='application/octet-stream' id='artifacts-data'>{data}</script>"
        f"<script>{_DOWNLOAD_SCRIPT}</script>"
    )
