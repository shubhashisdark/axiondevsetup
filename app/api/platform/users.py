"""Current user profile endpoints (/api/v1/users/*)."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.core.auth_deps import get_current_user
from app.database.models.auth import User
from app.modules.auth.schemas import UserResponse

router = APIRouter(prefix="/users", tags=["Users"])


@router.get("/me", response_model=UserResponse)
async def get_me(current_user: User = Depends(get_current_user)) -> UserResponse:
    """Return the authenticated user's profile."""
    return UserResponse.model_validate(current_user)
