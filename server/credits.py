"""Profiles and the credit ledger (hosting plan, section 4).

Rules that every function here follows:
- every balance change starts with SELECT ... FROM profiles WHERE user_id = %s FOR UPDATE in the
  same transaction, so one user's changes are serialised;
- every ledger row has a fixed idempotency key; a duplicate is "already done", never a second row;
- the ledger is append-only (a trigger enforces it); balance = sum(amount).
"""
from __future__ import annotations

import hashlib

FREE_GRANT = 34_000
CREDITS_PER_TEACHER = 1_000
MIN_STEPS, MAX_STEPS = 100, 60_000


def run_cost(steps: int, teachers: int) -> int:
    return int(steps) + CREDITS_PER_TEACHER * int(teachers)


def normalize_email(email: str) -> str:
    """Lowercase; drop +tags; for Gmail also drop dots (they all reach the same inbox)."""
    email = (email or "").strip().lower()
    local, _, domain = email.partition("@")
    local = local.split("+", 1)[0]
    if domain in ("gmail.com", "googlemail.com"):
        local, domain = local.replace(".", ""), "gmail.com"
    return f"{local}@{domain}"


def email_hash(email: str) -> str:
    return hashlib.sha256(normalize_email(email).encode()).hexdigest()


def lock_profile(c, user_id: str) -> dict:
    row = c.execute("select * from profiles where user_id = %s for update", (user_id,)).fetchone()
    if row is None:
        raise LookupError("no profile")
    return row


def balance(c, user_id: str) -> int:
    return int(c.execute("select coalesce(sum(amount), 0) as b from credit_ledger where user_id = %s",
                         (user_id,)).fetchone()["b"])


def add_entry(c, user_id: str | None, amount: int, kind: str, key: str, run_id=None, payment_id=None,
              note: str | None = None) -> bool:
    """Append one ledger row. False if the key was already used (the change already happened)."""
    row = c.execute(
        "insert into credit_ledger (user_id, amount, kind, run_id, payment_id, idempotency_key, note) "
        "values (%s, %s, %s, %s, %s, %s, %s) on conflict (idempotency_key) do nothing returning id",
        (user_id, int(amount), kind, run_id, payment_id, key, note)).fetchone()
    return row is not None


def ensure_profile(db, user_id: str, email: str | None) -> dict:
    """Create the profile on first sign-in, and pay the free grant once the email is verified.

    Returns {profile, balance, granted_now, grant_note}."""
    with db.tx() as c:
        if c.execute("select 1 from auth.users where id = %s", (user_id,)).fetchone() is None:
            raise PermissionError("account no longer exists")
        c.execute("insert into profiles (user_id, email) values (%s, %s) on conflict (user_id) do nothing",
                  (user_id, email))
        prof = lock_profile(c, user_id)
        granted_now, note = False, None
        if not prof["free_grant_given"]:
            user = c.execute("select email, email_confirmed_at, is_anonymous from auth.users where id = %s",
                             (user_id,)).fetchone()
            if user is None or user["is_anonymous"] or not user["email"]:
                note = "Sign in with an email address to get your free credits."
            elif user["email_confirmed_at"] is None:
                note = "Confirm your email address to get your free credits."
            else:
                fresh = c.execute("insert into free_grants (email_hash) values (%s) on conflict do nothing "
                                  "returning email_hash", (email_hash(user["email"]),)).fetchone()
                if fresh is None:
                    note = "This email address has already had its free credits."
                else:
                    granted_now = add_entry(c, user_id, FREE_GRANT, "free_grant", f"grant:{user_id}",
                                            note="free credits for a new verified account")
                c.execute("update profiles set free_grant_given = true where user_id = %s", (user_id,))
                prof["free_grant_given"] = True
        return dict(profile=prof, balance=balance(c, user_id), granted_now=granted_now, grant_note=note)
