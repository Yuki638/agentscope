# -*- coding: utf-8 -*-
"""Concurrency tests for ``PATCH /mcp/{id}`` and ``PATCH /agent/{id}``."""
from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import patch

import httpx
from fakeredis.aioredis import FakeRedis
from fastapi import FastAPI

from agentscope.app._router._agent import agent_router
from agentscope.app._router._mcp import mcp_router
from agentscope.app._service import ResourceAccessService, SessionService
from agentscope.app.access import DenyAllResourceAccessPolicy
from agentscope.app.deps import (
    get_current_user_id,
    get_mcp_hubs,
    get_storage,
)
from agentscope.app.hub import MCPCard, MCPHubBase
from agentscope.app.message_bus import InMemoryMessageBus
from agentscope.app.storage import (
    AgentData,
    AgentRecord,
    AsyncSQLAlchemyStorage,
    MCPRecord,
    RedisStorage,
    StorageBase,
)
from agentscope.mcp import HttpMCPConfig, MCPClient

USER = "u1"


class _PausedPipeline:
    """Pause after reading a record or just before committing a write."""

    def __init__(
        self,
        inner: Any,
        gate: "_PauseGate",
    ) -> None:
        self._inner = inner
        self._gate = gate

    async def __aenter__(self) -> "_PausedPipeline":
        await self._inner.__aenter__()
        return self

    async def __aexit__(
        self,
        exc_type: Any,
        exc: Any,
        tb: Any,
    ) -> Any:
        return await self._inner.__aexit__(exc_type, exc, tb)

    async def get(self, *args: Any, **kwargs: Any) -> Any:
        """Optionally yield the original snapshot before the name check."""
        value = await self._inner.get(*args, **kwargs)
        if self._gate.after_read:
            await self._gate.maybe_pause()
        return value

    async def execute(self, *args: Any, **kwargs: Any) -> Any:
        """Pause before the first EXEC when armed so a rival can commit."""
        if not self._gate.after_read:
            await self._gate.maybe_pause()
        return await self._inner.execute(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _PauseGate:
    """One-shot pause barrier used to deterministically interleave writers."""

    def __init__(self) -> None:
        self.armed = False
        self.after_read = False
        self.paused = asyncio.Event()
        self.resume = asyncio.Event()

    async def maybe_pause(self) -> None:
        """Suspend the first caller while armed until ``resume`` is set."""
        if self.armed:
            self.armed = False
            self.paused.set()
            await self.resume.wait()


class _PausedFakeRedis(FakeRedis):
    """FakeRedis whose transaction pipelines consult a ``_PauseGate``."""

    def __init__(self) -> None:
        super().__init__(decode_responses=True)
        self.gate = _PauseGate()

    def pipeline(self, *args: Any, **kwargs: Any) -> Any:
        """Return a pipeline wrapped with the pause gate."""
        return _PausedPipeline(
            super().pipeline(*args, **kwargs),
            self.gate,
        )


class _PausedHub(MCPHubBase):
    """Minimal hub that pauses ``get_mcp`` once to widen the PATCH window."""

    def __init__(self, card: MCPCard) -> None:
        self._card = card
        self.gate = _PauseGate()

    async def list_mcps(self, user_id: str) -> list[MCPCard]:
        """List the single card provided by this test hub."""
        _ = user_id
        return [self._card]

    async def get_mcp(self, user_id: str, card_id: str) -> MCPCard:
        """Pause the lookup when armed, then return the test card."""
        _ = user_id, card_id
        await self.gate.maybe_pause()
        return self._card


class _PausedSQLStorage(AsyncSQLAlchemyStorage):
    """SQL storage that pauses once between read and conditional UPDATE."""

    def __init__(self, url: str) -> None:
        super().__init__(url)
        self.gate = _PauseGate()

    def _session(self) -> Any:
        inner = super()._session()
        gate = self.gate

        class _SessionProxy:
            async def __aenter__(self) -> "_SessionProxy":
                await inner.__aenter__()
                return self

            async def __aexit__(
                self,
                exc_type: Any,
                exc: Any,
                tb: Any,
            ) -> Any:
                return await inner.__aexit__(exc_type, exc, tb)

            async def get(self, *args: Any, **kwargs: Any) -> Any:
                """Optionally pause once the target row has been read."""
                row = await inner.get(*args, **kwargs)
                if gate.after_read:
                    await gate.maybe_pause()
                return row

            async def execute(
                self,
                stmt: Any,
                *args: Any,
                **kwargs: Any,
            ) -> Any:
                """Pause before conditional UPDATE statements when armed."""
                if not gate.after_read and getattr(stmt, "is_update", False):
                    await gate.maybe_pause()
                return await inner.execute(stmt, *args, **kwargs)

            def __getattr__(self, name: str) -> Any:
                return getattr(inner, name)

        return _SessionProxy()


async def _check_rename_after_delete(
    case: IsolatedAsyncioTestCase,
    storage: StorageBase,
    gate: _PauseGate,
) -> None:
    """A name taken only after the target disappeared cannot cause 409."""
    first = _make_mcp_record("alpha")
    second = _make_mcp_record("beta")
    await storage.upsert_mcp(USER, first)
    await storage.upsert_mcp(USER, second)
    url = f"/mcp/{first.id}"
    gate.after_read = True
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=_build_mcp_app(storage)),
        base_url="http://t",
    ) as client:

        async def delete_then_claim() -> httpx.Response:
            """Only claim the free name after the original MCP is gone."""
            deleted = await client.delete(url)
            case.assertEqual(deleted.status_code, 204)
            return await client.patch(
                f"/mcp/{second.id}",
                json={"name": "shared"},
            )

        late, winner = await _overlap(
            gate,
            lambda: client.patch(url, json={"name": "shared"}),
            delete_then_claim,
        )

    case.assertEqual(winner.status_code, 200)
    case.assertIsNone(await storage.get_mcp(USER, first.id))
    for name in ("alpha", "beta"):
        case.assertIsNone(await storage.get_mcp_by_name(USER, name))
    holder = await storage.get_mcp_by_name(USER, "shared")
    assert holder is not None
    case.assertEqual((holder.id, holder.name), (second.id, "shared"))
    case.assertEqual(late.status_code, 404)


def _make_mcp_record(
    name: str = "search",
    *,
    hub_id: str | None = None,
    card_id: str | None = None,
) -> MCPRecord:
    return MCPRecord(
        user_id=USER,
        hub_id=hub_id,
        card_id=card_id,
        client=MCPClient(
            name=name,
            is_stateful=False,
            mcp_config=HttpMCPConfig(
                url="http://127.0.0.1:9/mcp",
                headers={"Authorization": "Bearer SECRET-TOKEN"},
            ),
        ),
        values={"api_key": "SECRET-TOKEN"},
    )


def _build_mcp_app(
    storage: StorageBase,
    hubs: dict[str, MCPHubBase] | None = None,
) -> FastAPI:
    app = FastAPI()
    app.include_router(mcp_router)
    app.dependency_overrides.update(
        {
            get_storage: lambda: storage,
            get_mcp_hubs: lambda: hubs or {},
            get_current_user_id: lambda: USER,
        },
    )
    return app


def _build_agent_app(storage: StorageBase) -> FastAPI:
    app = FastAPI()
    app.include_router(agent_router)
    app.state.resource_access_service = ResourceAccessService(
        storage,
        DenyAllResourceAccessPolicy(),
    )
    app.state.session_service = SessionService(storage, InMemoryMessageBus())
    app.dependency_overrides.update(
        {
            get_storage: lambda: storage,
            get_current_user_id: lambda: USER,
        },
    )
    return app


async def _overlap(
    gate: _PauseGate,
    first: Callable[[], Any],
    second: Callable[[], Any],
) -> tuple[httpx.Response, httpx.Response]:
    """Start *first*, pause at *gate*, complete *second*, then resume."""
    gate.armed = True
    # Bound the entire interleaving, including the second request: a
    # coarse lock must fail the test rather than hang the suite.
    async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
        task_a = tasks.create_task(first())
        try:
            await gate.paused.wait()
            resp_b = await second()
        finally:
            gate.resume.set()
    return task_a.result(), resp_b


async def _check_independent_mcps(
    case: IsolatedAsyncioTestCase,
    storage: StorageBase,
    gate: _PauseGate,
) -> None:
    """B can claim its own name while A is paused before committing."""
    first = _make_mcp_record("alpha")
    second = _make_mcp_record("beta")
    await storage.upsert_mcp(USER, first)
    await storage.upsert_mcp(USER, second)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=_build_mcp_app(storage)),
        base_url="http://t",
    ) as client:
        ra, rb = await _overlap(
            gate,
            lambda: client.patch(f"/mcp/{first.id}", json={"name": "alpha2"}),
            lambda: client.patch(f"/mcp/{second.id}", json={"name": "beta2"}),
        )
    for record, response, new_name in (
        (first, ra, "alpha2"),
        (second, rb, "beta2"),
    ):
        case.assertEqual(response.status_code, 200)
        case.assertEqual(response.json()["id"], record.id)
        case.assertEqual(response.json()["name"], new_name)
        case.assertIsNone(await storage.get_mcp_by_name(USER, record.name))
        stored = await storage.get_mcp_by_name(USER, new_name)
        assert stored is not None
        case.assertEqual((stored.id, stored.name), (record.id, new_name))


async def _check_independent_agents(
    case: IsolatedAsyncioTestCase,
    storage: StorageBase,
    gate: _PauseGate,
) -> None:
    """B can edit its prompt while A is paused during a rename."""
    first, second = [
        await storage.upsert_agent(
            USER,
            AgentRecord(
                user_id=USER,
                data=AgentData(name=name, system_prompt=prompt),
            ),
        )
        for name, prompt in (("alice", "p1"), ("bob", "p2"))
    ]
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=_build_agent_app(storage)),
        base_url="http://t",
    ) as client:
        ra, rb = await _overlap(
            gate,
            lambda: client.patch(f"/agent/{first}", json={"name": "alice2"}),
            lambda: client.patch(
                f"/agent/{second}",
                json={"system_prompt": "new"},
            ),
        )
    for agent_id, response, name, prompt in (
        (first, ra, "alice2", "p1"),
        (second, rb, "bob", "new"),
    ):
        case.assertEqual(response.status_code, 200)
        case.assertEqual(response.json()["id"], agent_id)
        stored = await storage.get_agent(USER, agent_id)
        assert stored is not None
        case.assertEqual(stored.data.name, name)
        case.assertEqual(stored.data.system_prompt, prompt)


class RedisPatchConcurrencyTest(IsolatedAsyncioTestCase):
    """Concurrent PATCH / DELETE serialization on ``RedisStorage``."""

    def _new_redis_storage(self) -> tuple[_PausedFakeRedis, RedisStorage]:
        redis = _PausedFakeRedis()
        storage = RedisStorage()
        storage._client = redis  # pylint: disable=protected-access
        return redis, storage

    async def test_independent_mcps(self) -> None:
        """Unrelated MCPs can be patched independently."""
        redis, storage = self._new_redis_storage()
        self.addAsyncCleanup(redis.aclose)
        await _check_independent_mcps(self, storage, redis.gate)

    async def test_independent_agents(self) -> None:
        """Unrelated agents can be patched independently."""
        redis, storage = self._new_redis_storage()
        self.addAsyncCleanup(redis.aclose)
        await _check_independent_agents(self, storage, redis.gate)

    async def test_mcp_rename_vs_disable_preserves_both(self) -> None:
        """Overlapping rename and disable keep both fields."""
        redis, storage = self._new_redis_storage()
        record = _make_mcp_record()
        await storage.upsert_mcp(USER, record)
        app = _build_mcp_app(storage)
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://t",
        ) as client:
            url = f"/mcp/{record.id}"
            ra, rb = await _overlap(
                redis.gate,
                lambda: client.patch(url, json={"name": "search_v2"}),
                lambda: client.patch(url, json={"enabled": False}),
            )
            self.assertEqual(ra.status_code, 200)
            self.assertEqual(rb.status_code, 200)

            stored = await storage.get_mcp(USER, record.id)
            assert stored is not None
            self.assertEqual(stored.client.name, "search_v2")
            self.assertFalse(stored.enabled)
            self.assertIsNone(await storage.get_mcp_by_name(USER, "search"))
            self.assertIsNotNone(
                await storage.get_mcp_by_name(USER, "search_v2"),
            )

    async def test_mcp_rename_vs_delete_does_not_resurrect(self) -> None:
        """A PATCH overlapping a DELETE returns 404 and leaves it deleted."""
        redis, storage = self._new_redis_storage()
        record = _make_mcp_record()
        await storage.upsert_mcp(USER, record)
        app = _build_mcp_app(storage)
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://t",
        ) as client:
            url = f"/mcp/{record.id}"
            ra, rb = await _overlap(
                redis.gate,
                lambda: client.patch(url, json={"name": "search_v2"}),
                lambda: client.delete(url),
            )
            self.assertEqual(ra.status_code, 404)
            self.assertEqual(rb.status_code, 204)
            self.assertIsNone(await storage.get_mcp(USER, record.id))
            self.assertEqual((await client.get("/mcp")).json(), [])
            self.assertIsNone(await storage.get_mcp_by_name(USER, "search"))
            self.assertIsNone(
                await storage.get_mcp_by_name(USER, "search_v2"),
            )

    async def test_mcp_values_rerender_vs_disable_and_delete(self) -> None:
        """Concurrent disable or delete during ``hub.get_mcp`` is respected."""
        card = MCPCard(
            hub_id="testhub",
            name="search",
            inputs_schema={
                "type": "object",
                "properties": {"api_key": {"type": "string"}},
                "required": ["api_key"],
            },
            config_template={
                "type": "http_mcp",
                "url": "http://127.0.0.1:9/mcp",
                "headers": {"Authorization": "Bearer ${api_key}"},
            },
        )
        # Case 1: values PATCH overlaps disable + rename.
        _, storage = self._new_redis_storage()
        hub = _PausedHub(card)
        record = _make_mcp_record(hub_id="testhub", card_id=card.id)
        await storage.upsert_mcp(USER, record)
        app = _build_mcp_app(storage, hubs={"testhub": hub})
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://t",
        ) as client:
            url = f"/mcp/{record.id}"
            ra, rb = await _overlap(
                hub.gate,
                lambda: client.patch(
                    url,
                    json={"values": {"api_key": "NEW-SECRET"}},
                ),
                lambda: client.patch(
                    url,
                    json={"name": "search_v2", "enabled": False},
                ),
            )
            self.assertEqual(ra.status_code, 200)
            self.assertEqual(rb.status_code, 200)
            stored = await storage.get_mcp(USER, record.id)
            assert stored is not None
            self.assertEqual(stored.client.name, "search_v2")
            self.assertFalse(stored.enabled)
            self.assertEqual(stored.values["api_key"], "NEW-SECRET")

        # Case 2: values PATCH overlaps DELETE while awaiting hub.
        _, storage2 = self._new_redis_storage()
        hub2 = _PausedHub(card)
        record2 = _make_mcp_record(hub_id="testhub", card_id=card.id)
        await storage2.upsert_mcp(USER, record2)
        app2 = _build_mcp_app(storage2, hubs={"testhub": hub2})
        transport2 = httpx.ASGITransport(
            app=app2,
            raise_app_exceptions=False,
        )
        async with httpx.AsyncClient(
            transport=transport2,
            base_url="http://t",
        ) as client2:
            url2 = f"/mcp/{record2.id}"
            ra, rb = await _overlap(
                hub2.gate,
                lambda: client2.patch(
                    url2,
                    json={"values": {"api_key": "NEW-SECRET"}},
                ),
                lambda: client2.delete(url2),
            )
            self.assertEqual(ra.status_code, 404)
            self.assertEqual(rb.status_code, 204)
            self.assertIsNone(await storage2.get_mcp(USER, record2.id))

    async def test_mcp_concurrent_rename_collision_returns_409(self) -> None:
        """Two MCPs racing to claim the same name produce one 200 and 409."""
        redis, storage = self._new_redis_storage()
        rec_a = _make_mcp_record(name="alpha")
        rec_b = _make_mcp_record(name="beta")
        await storage.upsert_mcp(USER, rec_a)
        await storage.upsert_mcp(USER, rec_b)
        app = _build_mcp_app(storage)
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://t",
        ) as client:
            ra, rb = await _overlap(
                redis.gate,
                lambda: client.patch(
                    f"/mcp/{rec_a.id}",
                    json={"name": "shared"},
                ),
                lambda: client.patch(
                    f"/mcp/{rec_b.id}",
                    json={"name": "shared"},
                ),
            )
            self.assertEqual(rb.status_code, 200)
            self.assertEqual(ra.status_code, 409)
            winner = await storage.get_mcp_by_name(USER, "shared")
            assert winner is not None
            self.assertEqual(winner.id, rec_b.id)

    async def test_agent_rename_vs_system_prompt_preserves_both(self) -> None:
        """Overlapping agent PATCHes merge cleanly instead of losing writes."""
        redis, storage = self._new_redis_storage()
        agent_id = await storage.upsert_agent(
            USER,
            AgentRecord(
                user_id=USER,
                data=AgentData(name="helper", system_prompt="v1"),
            ),
        )
        app = _build_agent_app(storage)
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://t",
        ) as client:
            url = f"/agent/{agent_id}"
            ra, rb = await _overlap(
                redis.gate,
                lambda: client.patch(url, json={"name": "helper_v2"}),
                lambda: client.patch(url, json={"system_prompt": "v2"}),
            )
            self.assertEqual(ra.status_code, 200)
            self.assertEqual(rb.status_code, 200)
            stored = await storage.get_agent(USER, agent_id)
            assert stored is not None
            self.assertEqual(stored.data.name, "helper_v2")
            self.assertEqual(stored.data.system_prompt, "v2")

    async def test_agent_rename_vs_delete_does_not_resurrect(self) -> None:
        """An agent PATCH overlapping DELETE returns 404 and stays deleted."""
        redis, storage = self._new_redis_storage()
        agent_id = await storage.upsert_agent(
            USER,
            AgentRecord(
                user_id=USER,
                data=AgentData(name="helper", system_prompt="v1"),
            ),
        )
        app = _build_agent_app(storage)
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://t",
        ) as client:
            url = f"/agent/{agent_id}"
            ra, rb = await _overlap(
                redis.gate,
                lambda: client.patch(url, json={"name": "helper_v2"}),
                lambda: client.delete(url),
            )
            self.assertEqual(ra.status_code, 404)
            self.assertEqual(rb.status_code, 204)
            self.assertIsNone(await storage.get_agent(USER, agent_id))
            self.assertEqual(await storage.list_agents(USER), [])

    async def test_mcp_deleted_before_name_taken(self) -> None:
        """An intervening delete takes precedence over a later collision."""
        redis, storage = self._new_redis_storage()
        self.addAsyncCleanup(redis.aclose)
        await _check_rename_after_delete(self, storage, redis.gate)

    async def test_mcp_missing_delete_with_one_connection(self) -> None:
        """A repeated DELETE needs only one Redis connection."""
        redis = FakeRedis(max_connections=1, decode_responses=True)
        self.addAsyncCleanup(redis.aclose)
        storage = await self.enterAsyncContext(
            RedisStorage(connection_pool=redis.connection_pool),
        )
        record = _make_mcp_record()
        await storage.upsert_mcp(USER, record)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(
                app=_build_mcp_app(storage),
                raise_app_exceptions=False,
            ),
            base_url="http://t",
        ) as client:
            url = f"/mcp/{record.id}"
            self.assertEqual((await client.delete(url)).status_code, 204)
            self.assertEqual((await client.delete(url)).status_code, 404)

    async def test_mcp_disable_during_unrelated_renames(self) -> None:
        """Renaming B repeatedly must not exhaust the retries of A."""
        await self._check_mcp_during_renames(delete=False)

    async def test_mcp_delete_during_unrelated_renames(self) -> None:
        """Renaming B repeatedly must not block the deletion of A."""
        await self._check_mcp_during_renames(delete=True)

    async def _check_mcp_during_renames(self, *, delete: bool) -> None:
        """Run a peer PATCH before every attempt to commit A's change."""
        redis, storage = self._new_redis_storage()
        self.addAsyncCleanup(redis.aclose)
        peer = await self.enterAsyncContext(
            RedisStorage(connection_pool=redis.connection_pool),
        )
        first = _make_mcp_record("alpha")
        second = _make_mcp_record("beta")
        await storage.upsert_mcp(USER, first)
        await storage.upsert_mcp(USER, second)
        renames = 0
        async with (
            httpx.AsyncClient(
                transport=httpx.ASGITransport(
                    app=_build_mcp_app(storage),
                    raise_app_exceptions=False,
                ),
                base_url="http://t",
            ) as client,
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=_build_mcp_app(peer)),
                base_url="http://t",
            ) as other,
        ):

            async def rename_other() -> None:
                """Use a separate client to avoid reentering this hook."""
                nonlocal renames
                renames += 1
                response = await other.patch(
                    f"/mcp/{second.id}",
                    json={"name": f"beta{renames}"},
                )
                self.assertEqual(response.status_code, 200)

            with patch.object(redis.gate, "maybe_pause", rename_other):
                async with asyncio.timeout(5):
                    url = f"/mcp/{first.id}"
                    if delete:
                        response = await client.delete(url)
                    else:
                        response = await client.patch(
                            url,
                            json={"enabled": False},
                        )

        self.assertGreater(renames, 0)
        holder = await storage.get_mcp_by_name(USER, f"beta{renames}")
        assert holder is not None
        self.assertEqual(holder.id, second.id)
        self.assertEqual(
            response.status_code,
            204 if delete else 200,
            f"{renames} peer writes",
        )
        stored = await storage.get_mcp(USER, first.id)
        if delete:
            self.assertIsNone(stored)
            self.assertIsNone(await storage.get_mcp_by_name(USER, "alpha"))
        else:
            assert stored is not None
            self.assertFalse(stored.enabled)
            self.assertEqual(stored.name, "alpha")

    async def test_agent_chat_config_retry_keeps_nested_patch(self) -> None:
        """Retrying a ``chat_config`` PATCH does not drop the nested key."""
        redis, storage = self._new_redis_storage()
        agent_id = await storage.upsert_agent(
            USER,
            AgentRecord(
                user_id=USER,
                data=AgentData(name="helper", system_prompt="v1"),
            ),
        )
        app = _build_agent_app(storage)
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://t",
        ) as client:
            url = f"/agent/{agent_id}"
            ra, rb = await _overlap(
                redis.gate,
                lambda: client.patch(
                    url,
                    json={"chat_config": {"react_config": {"max_iters": 7}}},
                ),
                lambda: client.patch(url, json={"name": "helper_v2"}),
            )
            self.assertEqual(ra.status_code, 200)
            self.assertEqual(rb.status_code, 200)
            stored = await storage.get_agent(USER, agent_id)
            assert stored is not None
            self.assertEqual(stored.data.name, "helper_v2")
            self.assertEqual(stored.data.chat_config.react_config.max_iters, 7)


class SQLPatchConcurrencyTest(IsolatedAsyncioTestCase):
    """Concurrent PATCH / DELETE serialization on SQL storage."""

    async def asyncSetUp(self) -> None:
        self._storage = await self.enterAsyncContext(
            _PausedSQLStorage("sqlite+aiosqlite:///:memory:"),
        )

    async def test_independent_mcps(self) -> None:
        """Unrelated MCPs can be patched independently."""
        await _check_independent_mcps(self, self._storage, self._storage.gate)

    async def test_independent_agents(self) -> None:
        """Unrelated agents can be patched independently."""
        await _check_independent_agents(
            self,
            self._storage,
            self._storage.gate,
        )

    async def test_mcp_rename_vs_disable_preserves_both(self) -> None:
        """SQL CAS retry preserves both concurrent MCP updates."""
        record = _make_mcp_record()
        await self._storage.upsert_mcp(USER, record)
        app = _build_mcp_app(self._storage)
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://t",
        ) as client:
            url = f"/mcp/{record.id}"
            ra, rb = await _overlap(
                self._storage.gate,
                lambda: client.patch(url, json={"name": "search_v2"}),
                lambda: client.patch(url, json={"enabled": False}),
            )
            self.assertEqual(ra.status_code, 200)
            self.assertEqual(rb.status_code, 200)
            stored = await self._storage.get_mcp(USER, record.id)
            assert stored is not None
            self.assertEqual(stored.client.name, "search_v2")
            self.assertFalse(stored.enabled)

    async def test_mcp_deleted_before_name_taken(self) -> None:
        """An intervening delete takes precedence over a later collision."""
        await _check_rename_after_delete(
            self,
            self._storage,
            self._storage.gate,
        )

    async def test_mcp_rename_vs_delete_does_not_resurrect(self) -> None:
        """SQL CAS returns 404 when a concurrent DELETE removes the MCP."""
        record = _make_mcp_record()
        await self._storage.upsert_mcp(USER, record)
        app = _build_mcp_app(self._storage)
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://t",
        ) as client:
            url = f"/mcp/{record.id}"
            ra, rb = await _overlap(
                self._storage.gate,
                lambda: client.patch(url, json={"name": "search_v2"}),
                lambda: client.delete(url),
            )
            self.assertEqual(ra.status_code, 404)
            self.assertEqual(rb.status_code, 204)
            self.assertIsNone(await self._storage.get_mcp(USER, record.id))

    async def test_agent_rename_vs_system_prompt_preserves_both(self) -> None:
        """SQL CAS retry preserves both concurrent agent updates."""
        agent_id = await self._storage.upsert_agent(
            USER,
            AgentRecord(
                user_id=USER,
                data=AgentData(name="helper", system_prompt="v1"),
            ),
        )
        app = _build_agent_app(self._storage)
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://t",
        ) as client:
            url = f"/agent/{agent_id}"
            ra, rb = await _overlap(
                self._storage.gate,
                lambda: client.patch(url, json={"name": "helper_v2"}),
                lambda: client.patch(url, json={"system_prompt": "v2"}),
            )
            self.assertEqual(ra.status_code, 200)
            self.assertEqual(rb.status_code, 200)
            stored = await self._storage.get_agent(USER, agent_id)
            assert stored is not None
            self.assertEqual(stored.data.name, "helper_v2")
            self.assertEqual(stored.data.system_prompt, "v2")

    async def test_agent_rename_vs_delete_does_not_resurrect(self) -> None:
        """SQL CAS returns 404 when a concurrent DELETE removes the agent."""
        agent_id = await self._storage.upsert_agent(
            USER,
            AgentRecord(
                user_id=USER,
                data=AgentData(name="helper", system_prompt="v1"),
            ),
        )
        app = _build_agent_app(self._storage)
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://t",
        ) as client:
            url = f"/agent/{agent_id}"
            ra, rb = await _overlap(
                self._storage.gate,
                lambda: client.patch(url, json={"name": "helper_v2"}),
                lambda: client.delete(url),
            )
            self.assertEqual(ra.status_code, 404)
            self.assertEqual(rb.status_code, 204)
            self.assertIsNone(await self._storage.get_agent(USER, agent_id))

    async def test_mcp_rename_collision_after_precheck(self) -> None:
        """The SQL unique constraint must protect an already checked name."""
        first = _make_mcp_record("alpha")
        second = _make_mcp_record("beta")
        await self._storage.upsert_mcp(USER, first)
        await self._storage.upsert_mcp(USER, second)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=_build_mcp_app(self._storage)),
            base_url="http://t",
        ) as client:
            ra, rb = await _overlap(
                self._storage.gate,
                lambda: client.patch(
                    f"/mcp/{first.id}",
                    json={"name": "shared"},
                ),
                lambda: client.patch(
                    f"/mcp/{second.id}",
                    json={"name": "shared"},
                ),
            )
        self.assertEqual((ra.status_code, rb.status_code), (409, 200))
        self.assertIsNone(await self._storage.get_mcp_by_name(USER, "beta"))
        for name, owner in (("alpha", first.id), ("shared", second.id)):
            stored = await self._storage.get_mcp_by_name(USER, name)
            assert stored is not None
            self.assertEqual((stored.id, stored.name), (owner, name))
