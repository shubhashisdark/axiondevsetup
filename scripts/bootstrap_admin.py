"""Idempotent CLI bootstrap script creating initial superadmin and default plans."""

from __future__ import annotations

import asyncio
import os
import sys

from sqlalchemy import select

from app.core.config import get_settings
from app.database.models.auth import User
from app.database.models.billing import BillingModel, Plan
from app.database.session import DatabaseManager
from app.modules.auth.service import AuthService
from app.modules.billing.service import BillingService


async def bootstrap() -> None:
    admin_email = os.environ.get("AXIOMDEV_ADMIN_EMAIL", "").strip().lower()
    admin_password = os.environ.get("AXIOMDEV_ADMIN_PASSWORD", "")
    if not admin_email or len(admin_password) < 12:
        print(
            "Set AXIOMDEV_ADMIN_EMAIL and AXIOMDEV_ADMIN_PASSWORD (min 12 chars) before running.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    settings = get_settings()
    db = DatabaseManager(settings)
    try:
        async for session in db.session():
            existing_admin = (
                await session.execute(select(User).where(User.email == admin_email))
            ).scalar_one_or_none()
            if existing_admin is None:
                user, org, _token = await AuthService(session, settings).register(
                    email=admin_email,
                    password=admin_password,
                    full_name="AxiomDev Superadmin",
                    organization_name="AxiomDev Platform Admin",
                    is_superadmin=True,
                )
                user.is_verified = True
                print(f"Created superadmin '{user.email}' (org={org.slug}).")
            else:
                print(f"Superadmin '{admin_email}' already exists; skipping.")

            billing = BillingService(session)
            for code, name, model, price, tokens in (
                ("free", "Free Developer", BillingModel.FREE, 0, 500_000),
                ("pro", "Pro", BillingModel.HYBRID, 2900, 10_000_000),
                ("payg", "Pay-As-You-Go", BillingModel.PAY_AS_YOU_GO, 0, 0),
            ):
                exists = (
                    await session.execute(select(Plan).where(Plan.code == code))
                ).scalar_one_or_none()
                if exists is None:
                    await billing.create_plan(
                        code=code,
                        name=name,
                        billing_model=model,
                        monthly_price_cents=price,
                        included_tokens=tokens,
                    )
                    print(f"Seeded plan '{code}'.")
    finally:
        await db.dispose()


if __name__ == "__main__":
    asyncio.run(bootstrap())
