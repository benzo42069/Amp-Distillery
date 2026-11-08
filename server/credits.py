"""Profiles and the credit ledger (hosting plan, section 4).

Rules that every function here follows:
- every balance change starts with SELECT ... FROM profiles WHERE user_id = %s FOR UPDATE in the
  same transaction, so one user's changes are serialised;
- every ledger row has a fixed idempotency key; a duplicate is "already done", never a second row;
- the ledger is append-only (a trigger enforces it); balance = sum(amount).
"""
from __future__ import annotations

import hashlib
import ipaddress
import re

FREE_GRANT = 34_000
CREDITS_PER_TEACHER = 1_000
MIN_STEPS, MAX_STEPS = 100, 60_000


# Free-grant abuse brakes (each new verified address is otherwise 34,000 credits of GPU time).
GRANTS_PER_DAY = 40          # across the whole site; past it, new accounts wait for tomorrow
# Per network (IPv4 /24 or IPv6 /64) and per browser, kept as hashes in grant_marks so a
# restart doesn't reset them. A mobile carrier can put many people behind one /24, so the
# network caps are generous; the browser one is the stricter of the two.
GRANTS_PER_NETWORK_DAY = 3
GRANTS_PER_NETWORK_30_DAYS = 10
NETWORK_MARK_DAYS = 30
BROWSER_MARK_DAYS = 365
BROWSER_ID_RE = re.compile(r"^[A-Za-z0-9_-]{16,64}$")
# Throwaway-inbox providers. Not a complete list; it stops the scripted, low-effort kind.
DISPOSABLE_DOMAINS = frozenset("""
mailinator.com guerrillamail.com guerrillamail.net guerrillamail.org guerrillamailblock.com sharklasers.com
grr.la pokemail.net spam4.me 10minutemail.com 10minutemail.net 10minutemail.co.uk 20minutemail.com
temp-mail.org temp-mail.io tempmail.com tempmail.net tempmailo.com tempmail.plus tempr.email
throwawaymail.com trashmail.com trashmail.net trashmail.de trashmail.io yopmail.com yopmail.fr yopmail.net
getnada.com nada.email dispostable.com maildrop.cc mailnesia.com mintemail.com mohmal.com mytemp.email
emailondeck.com fakeinbox.com fakemail.net fake-mail.net mailcatch.com mailpoof.com moakt.com
burnermail.io spambox.us spamgourmet.com mailsac.com inboxkitten.com tempinbox.com discard.email
discardmail.com discardmail.de emailfake.com emailtemporanea.net crazymailing.com mail.tm mail.gw
1secmail.com 1secmail.net 1secmail.org esiix.com wwjmp.com xojxe.com yoggm.com kzccv.com qiott.com
dropmail.me 10mail.org emltmp.com spymail.one firemailbox.club tmpmail.org tmpmail.net tmails.net
mailtemp.info tempmailaddress.com easytrashmail.com mailforspam.com spamfree24.org jetable.org
mytrashmail.com mt2015.com thankyou2010.com trash-mail.com wegwerfmail.de wegwerfmail.net einrot.com
byom.de mailexpire.com incognitomail.org anonbox.net armyspy.com cuvox.de dayrep.com einrot.de
fleckens.hu gustr.com jourrapide.com rhyta.com superrito.com teleworm.us
""".split())
def _network(ip: str | None) -> str | None:
    try:
        a = ipaddress.ip_address((ip or "").split("/")[0])
    except ValueError:
        return None
    return str(ipaddress.ip_network(f"{a}/{24 if a.version == 4 else 64}", strict=False))


def _mark(kind: str, value: str | None) -> str | None:
    return hashlib.sha256(f"grant-mark:{kind}:{value}".encode()).hexdigest() if value else None


def browser_mark(browser_id: str | None) -> str | None:
    """The hash of the random id the site keeps in this browser; None if it's missing or malformed."""
    return _mark("browser", browser_id) if browser_id and BROWSER_ID_RE.fullmatch(browser_id) else None


def _marked(c, kind: str, mark: str, days: int, cap: int) -> bool:
    """Whether this mark has `cap` or more grants in the last `days` days. Takes a lock on the
    mark until the transaction ends, so two sign-ins at once can't both slip under a cap."""
    c.execute("select pg_advisory_xact_lock(hashtextextended(%s, 0))", (mark,))
    return c.execute("select count(*) as n from grant_marks where kind = %s and mark = %s "
                     "and created_at > now() - make_interval(days => %s)", (kind, mark, days)).fetchone()["n"] >= cap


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


def ensure_profile(db, user_id: str, email: str | None, ip: str | None = None, browser_id: str | None = None) -> dict:
    """Create the profile on first sign-in, and pay the free grant once the email is verified,
    unless an abuse brake says no (throwaway inbox, this browser already had one, too many from
    one network, or today's budget).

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
            bm, nm = browser_mark(browser_id), _mark("network", _network(ip))
            if user is None or user["is_anonymous"] or not user["email"]:
                note = "Sign in with an email address to get your free credits."
            elif user["email_confirmed_at"] is None:
                note = "Confirm your email address to get your free credits."
            elif normalize_email(user["email"]).partition("@")[2] in DISPOSABLE_DOMAINS:
                note = "Free credits need a permanent email address, not a throwaway inbox."
                c.execute("update profiles set free_grant_given = true where user_id = %s", (user_id,))
                prof["free_grant_given"] = True
            elif c.execute("select count(*) as n from free_grants where created_at > now() - interval '1 day'"
                           ).fetchone()["n"] >= GRANTS_PER_DAY:
                note = "Today's free credits have all been given out. Check back tomorrow."  # retried later
            elif bm and _marked(c, "browser", bm, BROWSER_MARK_DAYS, 1):
                note = "Free credits have already been claimed from this browser."
                c.execute("update profiles set free_grant_given = true where user_id = %s", (user_id,))
                prof["free_grant_given"] = True
            elif nm and (_marked(c, "network", nm, 1, GRANTS_PER_NETWORK_DAY)
                         or _marked(c, "network", nm, NETWORK_MARK_DAYS, GRANTS_PER_NETWORK_30_DAYS)):
                note = "Free credits are limited per network. Check back in a few days."  # retried later
            else:
                fresh = c.execute("insert into free_grants (email_hash) values (%s) on conflict do nothing "
                                  "returning email_hash", (email_hash(user["email"]),)).fetchone()
                if fresh is None:
                    note = "This email address has already had its free credits."
                else:
                    granted_now = add_entry(c, user_id, FREE_GRANT, "free_grant", f"grant:{user_id}",
                                            note="free credits for a new verified account")
                    if granted_now:
                        for kind, mark in (("network", nm), ("browser", bm)):
                            if mark:
                                c.execute("insert into grant_marks (kind, mark) values (%s, %s)", (kind, mark))
                        c.execute("delete from grant_marks where (kind = 'network' and created_at < now() - "
                                  "make_interval(days => %s)) or (kind = 'browser' and created_at < now() - "
                                  "make_interval(days => %s))", (NETWORK_MARK_DAYS, BROWSER_MARK_DAYS))
                c.execute("update profiles set free_grant_given = true where user_id = %s", (user_id,))
                prof["free_grant_given"] = True
        return dict(profile=prof, balance=balance(c, user_id), granted_now=granted_now, grant_note=note)
