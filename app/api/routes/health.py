from fastapi import APIRouter

router = APIRouter(tags=["health"])


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/health/ready")
def ready() -> dict[str, str]:
    # Dependency checks (MySQL / Redis / Qdrant) will be added in A1-W1.
    return {"status": "ready"}
