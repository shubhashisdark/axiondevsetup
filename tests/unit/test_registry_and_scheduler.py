"""Phase 9 & 10 tests: Model Registry, alias routing, visibility isolation, and Async Scheduler."""

from __future__ import annotations

import asyncio
from uuid import uuid4

import httpx
import pytest

from app.core.config import Settings
from app.core.exceptions import ModelNotFoundError, ModelUnavailableError, OverloadError
from app.database.base import Base
from app.database.models.auth import User
from app.database.models.model_registry import ModelStatus, ModelVisibility, ProviderType
from app.database.models.org import Organization
from app.database.session import DatabaseManager
from app.modules.models.service import ModelRegistryService
from app.modules.providers.registry import ProviderRegistry
from app.modules.providers.schemas import ProviderConfig
from app.modules.scheduling.scheduler import LocalAsyncScheduler, RequestPriority

pytestmark = pytest.mark.unit


async def test_model_registry_discovery_aliases_and_tenant_visibility(
    test_settings: Settings,
) -> None:
    db = DatabaseManager(test_settings)
    providers = ProviderRegistry()

    def ollama_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={"models": [{"name": "llama3.2:latest", "size": 1000}]},
            )
        return httpx.Response(404)

    providers.register_from_config(
        ProviderConfig(
            name="ollama-primary",
            provider_type="ollama",
            base_url="http://127.0.0.1:11434",
            allow_private_urls=True,
        ),
        transport=httpx.MockTransport(ollama_handler),
    )

    try:
        async with db.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

        async for session in db.session():
            user = User(email="reg@axiomdev.io", password_hash="x" * 32)
            session.add(user)
            await session.flush()

            org_a = Organization(name="Org A", slug="org-a", owner_id=user.id)
            org_b = Organization(name="Org B", slug="org-b", owner_id=user.id)
            session.add_all([org_a, org_b])
            await session.flush()

            svc = ModelRegistryService(session, providers, test_settings)
            prov = await svc.register_provider(
                name="ollama-primary",
                provider_type=ProviderType.OLLAMA.value,
                base_url="http://127.0.0.1:11434",
            )

            discovered = await svc.discover_provider_models(prov.id)
            assert len(discovered) == 1
            assert discovered[0].model_id == "llama3.2:latest"

            # Add alias "default-chat" -> llama3.2:latest
            await svc.create_alias(model_pk=discovered[0].id, alias="default-chat")

            # Register Org A private model
            private_model = await svc.register_model(
                model_id="org-a/private-coder",
                display_name="Org A Private Coder",
                provider_id=prov.id,
                provider_model_id="qwen2.5-coder:7b",
                visibility=ModelVisibility.ORGANIZATION.value,
                organization_id=org_a.id,
            )

            # Org A sees public + its own model; Org B sees only public
            a_models = await svc.list_accessible_models(organization_id=org_a.id)
            b_models = await svc.list_accessible_models(organization_id=org_b.id)
            assert {m.model_id for m in a_models} == {"llama3.2:latest", "org-a/private-coder"}
            assert {m.model_id for m in b_models} == {"llama3.2:latest"}

            # Alias resolution works
            route = await svc.resolve_model_for_inference(
                requested_id="default-chat", organization_id=org_b.id
            )
            assert route.model.model_id == "llama3.2:latest"
            assert route.provider_client.config.name == "ollama-primary"

            # Org B cannot route to Org A's private model
            with pytest.raises(ModelNotFoundError):
                await svc.resolve_model_for_inference(
                    requested_id="org-a/private-coder", organization_id=org_b.id
                )

            # Deactivating a model raises ModelUnavailableError
            await svc.update_model(private_model.id, updates={"status": ModelStatus.UNAVAILABLE})
            with pytest.raises(ModelUnavailableError):
                await svc.resolve_model_for_inference(
                    requested_id="org-a/private-coder", organization_id=org_a.id
                )

            # Health check updates model status
            health = await svc.check_model_health(discovered[0].id)
            assert health["healthy"] is True
            assert health["status"] == ModelStatus.READY.value
    finally:
        await providers.close_all()
        await db.dispose()


async def test_scheduler_concurrency_priority_saturation_and_cancellation() -> None:
    scheduler = LocalAsyncScheduler(
        max_concurrent_per_model=1,
        max_concurrent_per_gpu=2,
        max_queue_size=2,
        queue_timeout_seconds=0.3,
    )

    execution_order: list[str] = []
    release_first = asyncio.Event()
    first_entered = asyncio.Event()

    async def hold_slot() -> None:
        async with scheduler.acquire(model_id="m1", gpu_node="gpu-0"):
            first_entered.set()
            await release_first.wait()

    async def queued_worker(label: str, priority: RequestPriority) -> None:
        async with scheduler.acquire(model_id="m1", gpu_node="gpu-0", priority=priority):
            execution_order.append(label)

    t_holder = asyncio.create_task(hold_slot())
    await first_entered.wait()

    # Queue low then high priority -> high must wake before low!
    t_low = asyncio.create_task(queued_worker("low", RequestPriority.LOW))
    await asyncio.sleep(0.02)
    t_high = asyncio.create_task(queued_worker("high", RequestPriority.HIGH))
    await asyncio.sleep(0.02)

    assert scheduler.stats().active_requests == 1
    assert scheduler.stats().queued_requests == 2

    # Third queued request exceeds max_queue_size=2 -> immediate 503 OverloadError
    with pytest.raises(OverloadError):
        async with scheduler.acquire(model_id="m1", gpu_node="gpu-0"):
            pass

    release_first.set()
    await asyncio.gather(t_holder, t_low, t_high)

    assert execution_order == ["high", "low"]
    assert scheduler.stats().active_requests == 0
    assert scheduler.stats().queued_requests == 0


async def test_scheduler_timeout_and_cancellation_cleanup() -> None:
    scheduler = LocalAsyncScheduler(
        max_concurrent_per_model=1,
        max_concurrent_per_gpu=1,
        max_queue_size=5,
        queue_timeout_seconds=0.1,
    )
    entered = asyncio.Event()
    release = asyncio.Event()

    async def holder() -> None:
        async with scheduler.acquire(model_id="m1", gpu_node="gpu-0"):
            entered.set()
            await release.wait()

    t_hold = asyncio.create_task(holder())
    await entered.wait()

    # Timeout triggers OverloadError
    with pytest.raises(OverloadError):
        async with scheduler.acquire(model_id="m1", gpu_node="gpu-0"):
            pass

    # Cancelled waiter cleans up cleanly
    async def cancelled_waiter() -> None:
        async with scheduler.acquire(model_id="m1", gpu_node="gpu-0"):
            pass

    t_cancel = asyncio.create_task(cancelled_waiter())
    await asyncio.sleep(0.02)
    t_cancel.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t_cancel

    release.set()
    await t_hold
    assert scheduler.stats().active_requests == 0
    assert scheduler.stats().queued_requests == 0
    assert str(uuid4())  # sanity
