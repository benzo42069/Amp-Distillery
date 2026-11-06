"""Make the "Sign in with Apple" client secret for Supabase. It expires; renew it before then.

Apple doesn't hand out a fixed secret: it is a JWT you sign with your Sign in with Apple key
(the .p8 file from developer.apple.com → Keys), valid for at most 6 months. Supabase needs it
in Authentication → Providers → Apple → Secret Key. Run this on your own computer:

    .venv/bin/python -m server.apple_secret --team-id ABCDE12345 --key-id XYZ987XYZ9 \\
        --client-id com.ampdistillery.web --p8 ~/Keys/AuthKey_XYZ987XYZ9.p8

It prints the secret and the date it expires. Paste the secret into Supabase, and put a
reminder in your calendar a week before that date (server/LAUNCH.md). Keep the .p8 file out of
the repo; nothing here stores it or sends it anywhere.
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import jwt

MAX_DAYS = 180  # Apple's limit is 6 months (15,777,000 s); stay just under it


def make_secret(team_id: str, key_id: str, client_id: str, private_key: str, days: int = MAX_DAYS,
                now: int | None = None) -> tuple[str, int]:
    if not 1 <= days <= MAX_DAYS:
        raise ValueError(f"days must be 1..{MAX_DAYS}")
    iat = int(now if now is not None else time.time())
    exp = iat + days * 86400
    token = jwt.encode(dict(iss=team_id, iat=iat, exp=exp, aud="https://appleid.apple.com", sub=client_id),
                       private_key, algorithm="ES256", headers=dict(kid=key_id))
    return token, exp


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--team-id", required=True, help="Apple Developer team id (10 characters)")
    ap.add_argument("--key-id", required=True, help="the Sign in with Apple key's id")
    ap.add_argument("--client-id", required=True, help="the Services ID, e.g. com.ampdistillery.web")
    ap.add_argument("--p8", required=True, type=Path, help="path to the AuthKey_….p8 file")
    ap.add_argument("--days", type=int, default=MAX_DAYS)
    a = ap.parse_args(argv)
    token, exp = make_secret(a.team_id, a.key_id, a.client_id, a.p8.read_text(), a.days)
    when = datetime.fromtimestamp(exp, timezone.utc).strftime("%Y-%m-%d")
    print(token)
    print(f"\nExpires {when}. Paste the line above into Supabase → Authentication → Providers → Apple → "
          f"Secret Key, and set a reminder for a week before {when}.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
