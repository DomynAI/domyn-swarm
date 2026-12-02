# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable
import time

from pydantic import SecretStr
import requests


class HttpWaitError(RuntimeError):
    pass


def wait_http_200(
    url: str,
    *,
    timeout_s: int,
    token: SecretStr | None = None,
    poll_interval_s: float = 5.0,
    now: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    http_get: Callable = requests.get,
    on_tick: Callable[[], None] | None = None,
) -> None:
    deadline = now() + timeout_s
    while now() < deadline:
        if on_tick:
            on_tick()
        try:
            if token:
                headers = {"Authorization": f"Bearer {token.get_secret_value()}"}
                r = http_get(url, headers=headers, timeout=5.0)
            else:
                r = http_get(url, timeout=5.0)
            if r.status_code == 200:
                return
        except requests.RequestException:
            pass
        sleep(poll_interval_s)
    raise HttpWaitError(f"Timeout waiting for {url} to return 200 OK")


def get_url_status(url: str, http_get: Callable = requests.get) -> int:
    try:
        r = http_get(url, timeout=5.0)
        return r.status_code
    except requests.RequestException:
        return -1  # Indicate failure to reach the URL
