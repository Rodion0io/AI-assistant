"""Trusted OS notification commands. Reminder text is passed as plain data."""

from __future__ import annotations

import asyncio
import base64
import html
import os
import shutil
import sys
from pathlib import Path

_WINDOWS_TOAST = r"""
$ErrorActionPreference = 'Stop'
$text = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($env:ASSISTANT_TOAST_TEXT))
[Windows.UI.Notifications.ToastNotificationManager, Windows, ContentType=WindowsRuntime] > $null
[Windows.UI.Notifications.ToastNotification, Windows, ContentType=WindowsRuntime] > $null
$xml = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent(
    [Windows.UI.Notifications.ToastTemplateType]::ToastText02)
$nodes = $xml.GetElementsByTagName('text')
$nodes.Item(0).AppendChild($xml.CreateTextNode('AI Assistant')) > $null
$nodes.Item(1).AppendChild($xml.CreateTextNode($text)) > $null
$toast = [Windows.UI.Notifications.ToastNotification]::new($xml)
[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier(
    '{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\WindowsPowerShell\v1.0\powershell.exe').Show($toast)
"""
_MAC_NOTIFICATION = """
on run argv
    display notification (item 1 of argv) with title "AI Assistant"
end run
"""


class DesktopNotifier:
    def __init__(self) -> None:
        if sys.platform == "win32":
            root = os.environ.get("SystemRoot", r"C:\Windows")
            path = Path(root) / "System32/WindowsPowerShell/v1.0/powershell.exe"
            if not path.is_file():
                raise OSError("Windows notification executable is unavailable.")
            self._executable = str(path)
        else:
            executable = shutil.which("osascript" if sys.platform == "darwin" else "notify-send")
            if executable is None:
                raise OSError("Desktop notification executable is unavailable.")
            self._executable = str(Path(executable).resolve())

    async def __call__(self, message: str) -> None:
        environment = None
        if sys.platform == "win32":
            script = base64.b64encode(_WINDOWS_TOAST.encode("utf-16-le")).decode("ascii")
            environment = {
                **os.environ,
                "ASSISTANT_TOAST_TEXT": base64.b64encode(message.encode("utf-8")).decode("ascii"),
            }
            args = ("-NoLogo", "-NoProfile", "-NonInteractive", "-EncodedCommand", script)
        elif sys.platform == "darwin":
            args = ("-e", _MAC_NOTIFICATION, "--", message)
        else:
            args = (
                "--app-name=AI Assistant",
                "--",
                "AI Assistant",
                html.escape(message, quote=False),
            )

        process = await asyncio.create_subprocess_exec(
            self._executable,
            *args,
            env=environment,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            if await process.wait() != 0:
                raise OSError("The desktop notification command failed.")
        finally:
            if process.returncode is None:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
                await process.wait()
