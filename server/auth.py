"""Check Supabase session tokens (hosting plan, section 2).

New Supabase projects sign session JWTs with an asymmetric key and publish the public half at
{SUPABASE_URL}/auth/v1/.well-known/jwks.json; older projects use a shared HS256 secret. Both
are supported: the key set when the token says so, the secret only if one is configured.
"""
from __future__ import annotations

import uuid

from dataclasses import dataclass

import jwt
from fastapi import HTTPException, Request

ASYMMETRIC = ("RS256", "ES256", "EdDSA")


@dataclass
class User:
    id: str
    email: str | None
    claims: dict


class Verifier:
    def __init__(self, supabase_url: str, jwt_secret: str = "", jwks_client=None):
        self.issuer = f"{supabase_url}/auth/v1" if supabase_url else None
        self.secret = jwt_secret
        self.jwks = jwks_client or (jwt.PyJWKClient(f"{self.issuer}/.well-known/jwks.json", cache_keys=True,
                                                    lifespan=600) if supabase_url else None)

    def verify(self, token: str) -> User:
        try:
            header = jwt.get_unverified_header(token)
            alg = header.get("alg")
            if alg in ASYMMETRIC and self.jwks is not None:
                key = self.jwks.get_signing_key_from_jwt(token).key
                algs = [alg]
            elif alg == "HS256" and self.secret:
                key, algs = self.secret, ["HS256"]
            else:
                raise jwt.InvalidTokenError(f"unexpected signing algorithm {alg!r}")
            claims = jwt.decode(token, key, algorithms=algs, audience="authenticated",
                                issuer=self.issuer, options={"require": ["exp", "sub", "aud"],
                                                             "verify_iss": self.issuer is not None})
        except jwt.PyJWKClientError as e:
            if "Unable to find a signing key" in str(e):
                raise HTTPException(401, "Please sign in again.") from None
            raise HTTPException(503, "Sign-in check is unavailable right now. Try again in a minute.") from None
        except jwt.PyJWTError as e:
            raise HTTPException(401, f"Please sign in again ({e}).") from None
        if claims.get("role") != "authenticated" or claims.get("is_anonymous"):
            raise HTTPException(401, "Please sign in.")
        try:
            uid = str(uuid.UUID(str(claims["sub"])))
        except ValueError:
            raise HTTPException(401, "Please sign in.") from None
        return User(id=uid, email=claims.get("email"), claims=claims)


def bearer(request: Request) -> str:
    h = request.headers.get("authorization", "")
    if not h.lower().startswith("bearer "):
        raise HTTPException(401, "Please sign in.")
    return h[7:].strip()
