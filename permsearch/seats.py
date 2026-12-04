"""The test seats: the people whose views the evaluation asks questions from.

Each seat is a person with a fixed set of group memberships. Some seats are real people found in
the benchmark's emails and meeting notes (so their private mail is in scope); the rest are
invented roles. Two seats test time: a contractor whose term has ended and one whose term has
not. Everyone in the directory who is not a seat gets one team, chosen by hash, so the company
has realistic departments without anyone choosing them by hand.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

from .policy import ALL_STAFF, all_groups

LEAF_TEAMS = (
    "platform",
    "runtime",
    "ml",
    "infra",
    "sre",
    "security",
    "devex",
    "releases",
    "product",
    "design",
    "sales",
    "partnerships",
    "marketing",
    "customer-success",
    "support",
    "finance",
    "people",
    "leadership",
    "legal",
)


@dataclass(frozen=True)
class Seat:
    """One test person: id, display name, groups, and groups whose membership has ended."""

    person: str
    display: str
    groups: tuple[str, ...]
    expired: tuple[str, ...] = field(default=())


SEATS: tuple[Seat, ...] = (
    Seat("p:seat-new-hire", "New hire, first week", (ALL_STAFF,)),
    Seat("p:seat-runtime-eng", "Runtime engineer", ("runtime",)),
    Seat("p:seat-platform-eng", "Platform engineer", ("platform",)),
    Seat("p:seat-ml-eng", "ML engineer", ("ml",)),
    Seat("p:seat-sre", "Site reliability engineer", ("sre",)),
    Seat("p:seat-security-eng", "Security engineer", ("security",)),
    Seat("p:seat-release-eng", "Release engineer", ("releases",)),
    Seat("p:seat-product-mgr", "Product manager", ("product",)),
    Seat("p:seat-designer", "Designer", ("design",)),
    Seat("p:seat-account-exec", "Account executive", ("sales",)),
    Seat("p:seat-partner-mgr", "Partnerships manager", ("partnerships",)),
    Seat("p:seat-marketer", "Marketing manager", ("marketing",)),
    Seat("p:seat-csm", "Customer success manager", ("customer-success",)),
    Seat("p:seat-support-agent", "Support agent", ("support",)),
    Seat("p:seat-finance-analyst", "Finance analyst", ("finance",)),
    Seat("p:seat-recruiter", "People operations partner", ("people",)),
    Seat("p:seat-counsel", "In house counsel", ("legal",)),
    Seat("p:seat-executive", "Executive", ("leadership",)),
    Seat("p:seat-contractor-active", "Contractor, term running", ("runtime",)),
    Seat("p:seat-contractor-ended", "Contractor, term ended", (), expired=("runtime", ALL_STAFF)),
    Seat("p:seat-no-groups", "Account with no groups", ()),
)


def team_of(person: str) -> str:
    """The one team a directory person who is not a seat belongs to, chosen by hash."""
    h = int(hashlib.sha256(("team:" + person).encode()).hexdigest(), 16)
    return LEAF_TEAMS[h % len(LEAF_TEAMS)]


def check_seats() -> None:
    """Fail fast if a seat names a group the tree does not have."""
    known = set(all_groups())
    for s in SEATS:
        for g in s.groups + s.expired:
            if g not in known:
                raise ValueError(f"{s.person} names unknown group {g}")


# Real people from the corpus, picked by the rule in docs/permsearch/protocol.md: named on at least
# 200 documents with a full name, ordered by SHA-256 of "seat:<id>", first four. They keep the team
# team_of gives them, like everyone else in the directory.
REAL_SEATS = ("p:aditya-rao", "p:maya-srinivasan", "p:priyom-das", "p:priya-shah")

# The order seats are tried in when a trial picks who asks.
SEAT_ORDER = tuple(s.person for s in SEATS) + REAL_SEATS
