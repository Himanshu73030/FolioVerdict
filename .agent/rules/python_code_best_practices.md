# Python Code Best Practices

A practical, modern standard for writing clean, maintainable, type-safe, and production-ready Python (3.12+).

---

## 1. Tooling & Project Layout

Standardize on fast, modern tooling configured inside a single `pyproject.toml`:

- **Package & Environment Management:** Use `uv` (or `poetry`) with locked dependencies (`uv.lock`).
- **Linting & Formatting:** Use `ruff` for both linting and code formatting (88 or 100 character line limit).
- **Static Type Checking:** Enforce strict type checking with `mypy` or `pyright` in CI.
- **Modular File Size:** Keep modules focused and under **300–400 lines**. Split large files by domain responsibility to improve readability and reduce context overhead during reviews.

### Recommended `src/` Layout

```text
project_root/
├── pyproject.toml
├── uv.lock
├── src/
│   └── my_app/
│       ├── __init__.py
│       ├── config.py
│       ├── models.py
│       ├── services/
│       └── api/
└── tests/
    ├── conftest.py
    └── test_services.py
```

---

## 2. Naming & Style Conventions (PEP 8)

| Construct | Convention | Example |
| :--- | :--- | :--- |
| Modules & Packages | `snake_case` | `user_service.py` |
| Functions & Variables | `snake_case` | `calculate_total_price()` |
| Classes & Exceptions | `PascalCase` | `PaymentProcessor`, `InvalidTokenError` |
| Constants | `UPPER_SNAKE_CASE` | `MAX_RETRY_ATTEMPTS = 3` |
| Booleans | `is_`, `has_`, `can_`, `should_` | `is_active`, `has_permission` |
| Internal / Private | Leading underscore `_` | `_parse_raw_payload()` |

---

## 3. Type Annotations & Data Modeling

- **Annotate all function signatures** (parameters and return types).
- **Use modern built-in generics (PEP 585 / 604):** Prefer `list[str]`, `dict[str, int]`, and `str | None` instead of legacy `typing.List`, `typing.Dict`, or `typing.Optional`.
- **Model data explicitly** instead of passing unstructured dictionaries around:
  - Use `@dataclass(slots=True, frozen=True)` for internal domain objects.
  - Use **Pydantic** (`BaseModel`) at system boundaries (API payloads, environment configs, external JSON).

```python
from dataclasses import dataclass
from pydantic import BaseModel, Field


class UserCreateRequest(BaseModel):
    email: str
    age: int = Field(ge=18)


@dataclass(slots=True, frozen=True)
class UserProfile:
    id: str
    email: str
    tags: list[str]
```

---

## 4. Functions & Control Flow

- **Single Responsibility:** A function should do one thing well. If you need comments to separate sections inside a function, extract helper functions.
- **Use Guard Clauses (Early Returns):** Flatten nested `if/else` blocks by handling edge cases and invalid states first.
- **Enforce Keyword-Only Arguments:** Use `*` in function signatures when accepting multiple boolean flags or optional parameters to prevent positional mix-ups.
- **Never Use Mutable Default Arguments:** Always default to `None` and initialize inside the function.

```python
# Good: Guard clauses, keyword-only arguments, safe defaults
def send_notification(
    user_id: str,
    message: str,
    *,
    channels: list[str] | None = None,
    urgent: bool = False,
) -> bool:
    if not message.strip():
        return False

    target_channels = channels or ["email"]
    ...
```

---

## 5. Error Handling & Logging

- **Catch Specific Exceptions:** Never use bare `except:` or broad `except Exception:` unless at a top-level worker/API boundary where the error is logged and handled cleanly.
- **Preserve Tracebacks with Exception Chaining:** Always use `raise NewError(...) from err` when translating low-level errors into domain exceptions.
- **Use Structured `logging` Over `print()`:** Never leave `print()` statements in production code; use the standard `logging` module (or `structlog`) with parameterized messages.

```python
import logging

logger = logging.getLogger(__name__)


class OrderProcessingError(Exception):
    """Raised when an order cannot be fulfilled."""


def charge_customer(order_id: str, amount_cents: int) -> None:
    try:
        gateway.charge(order_id=order_id, amount=amount_cents)
    except GatewayTimeoutError as err:
        logger.error("Payment gateway timed out for order_id=%s", order_id)
        raise OrderProcessingError(f"Failed to charge order {order_id}") from err
```

---

## 6. Pythonic Idioms & Resource Management

- **Use `pathlib.Path` over `os.path`:** Object-oriented path manipulation is cleaner and cross-platform safe.
- **Use Context Managers (`with`):** Always use `with` for files, database sessions, locks, and network clients to guarantee cleanup.
- **Prefer Generators for Large Datasets:** Use generator expressions `(x for x in items)` instead of list comprehensions `[x for x in items]` when streaming or iterating once.
- **Use `enumerate()` and `zip(..., strict=True)`:** Avoid manual index counters (`range(len(...))`), and pass `strict=True` to `zip()` to catch mismatched sequence lengths early.

```python
from pathlib import Path


def read_non_empty_lines(file_path: Path) -> list[str]:
    with file_path.open(encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]
```

---

## 7. Concurrency & Asyncio

- **Never Block the Event Loop:** In `async def` functions, never call synchronous blocking I/O (`time.sleep`, `requests.get`, heavy disk reads). Use `asyncio.sleep`, `httpx.AsyncClient`, or offload CPU-bound work to a process/thread pool (`asyncio.to_thread`).
- **Use `asyncio.TaskGroup`:** Prefer structured concurrency (`async with asyncio.TaskGroup() as tg:`) over untracked `asyncio.create_task()` calls so exceptions propagate cleanly and tasks are never orphaned.

---

## 8. Testing & Security Basics

### Testing (`pytest`)
- Follow the **Arrange – Act – Assert** pattern in every test.
- Use `@pytest.mark.parametrize` to test multiple inputs and edge cases without duplicating test functions.
- Mock external network/API boundaries, not internal business logic.

### Security Hygiene
- **Secrets:** Load API keys and credentials from environment variables or a secrets manager—never hardcode them or commit `.env` files.
- **SQL & Shell Injection:** Always use parameterized queries (`cursor.execute("SELECT * FROM users WHERE id = %s", (user_id,))`) and pass command arguments as a list to `subprocess.run(..., shell=False)`.
- **Untrusted Data:** Never use `eval()`, `exec()`, or `pickle.loads()` on untrusted user input.