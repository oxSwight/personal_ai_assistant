"""Entry point: `python -m app`.

Configuration errors (missing/invalid `.env`) and Google auth failures are caught
here and reported cleanly, so the user gets an actionable message instead of a raw
traceback.
"""

from __future__ import annotations

import asyncio
import logging
import sys

from pydantic import ValidationError

from app.bot.runner import run
from app.errors import ConfigurationError, GoogleAuthError


def main() -> int:
    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        logging.getLogger("app").info("Interrupted by user. Bye.")
        return 0
    except ValidationError as exc:
        print("❌ Invalid configuration. Check your .env file:\n", file=sys.stderr)
        print(exc, file=sys.stderr)
        return 2
    except (ConfigurationError, GoogleAuthError) as exc:
        print(f"❌ Startup error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
