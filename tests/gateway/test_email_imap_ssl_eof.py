"""Regression tests for the IMAP SSL UNEXPECTED_EOF crash class (t_e6d8d0e6).

On 2026-08-20 a transient IMAP SSL EOF during fetch produced a
``Fatal email adapter error (email_imap_fetch_failed)`` log line and (on older
builds) terminated the entire gateway — taking every messaging platform down
until systemd revived it. Two guardrails prevent recurrence:

1. The email adapter must treat a transient SSL EOF on fetch as a *recoverable*
   warning and must NOT escalate it to the fatal-error hook (no
   ``_set_fatal_error`` / ``_notify_fatal_error``). The IMAP handle is rebuilt
   on every poll, so the next interval simply reconnects and retries.
2. The gateway's fatal-error handler must NOT log ``Fatal ... adapter error``
   for *retryable* errors — it logs a recoverable warning instead — and it
   must leave the gateway running (no ``SystemExit`` / no
   ``_exit_with_failure``).

Both are asserted below.
"""

import asyncio
import logging
import os
import ssl
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.run import GatewayRunner


# ── Adapter: transient SSL EOF is recoverable, not fatal ─────────────────


def _make_email_adapter(address="hermes@test.com"):
    with patch.dict(
        os.environ,
        {
            "EMAIL_ADDRESS": address,
            "EMAIL_PASSWORD": "secret",
            "EMAIL_IMAP_HOST": "imap.test.com",
            "EMAIL_SMTP_HOST": "smtp.test.com",
        },
    ):
        from plugins.platforms.email.adapter import EmailAdapter

        return EmailAdapter(PlatformConfig(enabled=True))


class TestEmailSslEofRecoverable(unittest.TestCase):
    """A transient SSL EOF on fetch must NOT set a fatal error flag."""

    def test_ssl_eof_on_fetch_is_recoverable(self):
        adapter = _make_email_adapter()

        def _raise_ssl_eof(*a, **k):
            # Real class raised by CPython's ssl module on
            # ``[SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in violation
            # of protocol``. It is a subclass of OSError but must be caught
            # explicitly before the generic Exception branch.
            raise ssl.SSLEOFError(
                "EOF occurred in violation of protocol (_ssl.c:XYZ)"
            )

        with patch(
            "plugins.platforms.email.adapter.imaplib.IMAP4_SSL",
            _raise_ssl_eof,
        ):
            results = adapter._fetch_new_messages()

        # No partial messages; the fetch bailed before any dispatch.
        self.assertEqual(results, [])
        # The crucial assertion: a transient EOF must NOT escalate to the
        # fatal-error hook. _last_fetch_failed stays False and no fatal code
        # is ever set, so the gateway's reconnect machinery is never invoked
        # (and never crashes) for a self-healing hiccup.
        self.assertFalse(
            adapter._last_fetch_failed,
            "transient SSL EOF must not flag the fetch as failed",
        )
        self.assertIsNone(
            adapter.fatal_error_code,
            "transient SSL EOF must not set a fatal error code",
        )

    def test_other_exceptions_still_flag_fetch_failed(self):
        # Sanity: a *genuine* fetch failure still surfaces via the fatal hook
        # so the gateway reconnects — we did not accidentally suppress real
        # errors (regression guard for #80016).
        adapter = _make_email_adapter()

        def _raise_generic(*a, **k):
            raise OSError("connection reset by peer")

        with patch(
            "plugins.platforms.email.adapter.imaplib.IMAP4_SSL",
            _raise_generic,
        ):
            results = adapter._fetch_new_messages()

        self.assertEqual(results, [])
        self.assertTrue(
            adapter._last_fetch_failed,
            "a genuine fetch failure must still be flagged for reconnect",
        )


# ── Gateway: retryable email error must not log a fatal line ─────────────


def _make_runner_with_email():
    """Minimal GatewayRunner (object.__new__ pattern) with one email adapter.

    Mirrors ``_make_runner`` in test_adapter_connect_classification.py but
    populates just enough state for ``_handle_adapter_fatal_error_impl`` to run
    without touching the real filesystem or network.
    """
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(
        platforms={Platform.EMAIL: PlatformConfig(enabled=True)}
    )
    runner._running = True
    runner._shutdown_event = asyncio.Event()
    runner._exit_reason = None
    runner._exit_with_failure = False
    runner._exit_cleanly = False
    runner._failed_platforms = {}
    runner.adapters = {}
    runner.delivery_router = MagicMock()
    runner._running_agents = {}
    runner._pending_messages = {}
    runner._pending_approvals = {}
    runner._honcho_managers = {}
    runner._honcho_configs = {}
    runner._shutdown_all_gateway_honcho = lambda: None
    runner.session_store = MagicMock()
    return runner


class TestGatewayRetryableEmailNoFatalLog:
    """A retryable email fatal error must NOT read as a gateway crash."""

    @pytest.mark.asyncio
    async def test_retryable_email_error_logs_recoverable_not_fatal(
        self, monkeypatch, caplog
    ):
        runner = _make_runner_with_email()

        # Simulate the post-fix adapter state: a retryable email fetch error.
        adapter = _make_email_adapter()
        adapter._set_fatal_error(
            "email_imap_fetch_failed",
            "[SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in violation "
            "of protocol",
            retryable=True,
        )

        # Keep the handler self-contained: stub the side-effecting bits.
        monkeypatch.setattr(
            runner,
            "_update_platform_runtime_status",
            lambda *a, **k: None,
        )
        monkeypatch.setattr(
            runner,
            "_queue_retryable_fatal_platform",
            lambda *a, **k: runner._failed_platforms.setdefault(
                adapter.platform,
                {"config": None, "attempts": 0},
            ) is not None,
        )
        monkeypatch.setattr(
            runner, "_ensure_reconnect_watcher_running", lambda: None
        )
        monkeypatch.setattr(
            runner, "_safe_adapter_disconnect", AsyncMock()
        )
        stop_called = {"n": 0}
        monkeypatch.setattr(
            runner, "stop", lambda: stop_called.__setitem__("n", stop_called["n"] + 1)
        )

        with caplog.at_level(logging.WARNING, logger="gateway.run"):
            await runner._handle_adapter_fatal_error_impl(adapter)

        # The exact incident log line must NOT appear for a retryable error.
        fatal_lines = [
            r.message
            for r in caplog.records
            if "Fatal email adapter error" in r.message
            or "Fatal {} adapter error".format(adapter.platform.value) in r.message
        ]
        assert not fatal_lines, (
            f"retryable email error must not log a fatal line, got: {fatal_lines!r}"
        )
        # A recoverable warning must have been emitted instead.
        assert any(
            "Recoverable" in r.message and "email" in r.message
            for r in caplog.records
        ), f"expected a recoverable warning, got: {[r.message for r in caplog.records]!r}"

        # The gateway must stay alive: no failure exit, no stop().
        assert runner._exit_with_failure is False
        assert stop_called["n"] == 0
        # The retryable platform is queued for background reconnection.
        assert Platform.EMAIL in runner._failed_platforms


if __name__ == "__main__":
    unittest.main()
