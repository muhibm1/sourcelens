"""Who may read what at Redwood Inference: the written permission rule for the benchmark company.

EnterpriseRAG-Bench ships documents with no permissions at all, only a source, a title and the
text. This module derives permissions from structure the documents already carry (a Slack
channel name, the people on an email, the attendees of a meeting, the kind of system a record
lives in) by one fixed rule, written before any question was read. Nothing here is assigned by
hand to a single document.

A grant says: this principal (a group or one person) may read this document, at this scope.
Scope `body` covers ordinary passages; scope `internal` also covers passages marked internal
(staff-only sections of support tickets). A document with no grant is visible to nobody.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

ALL_STAFF = "all-staff"

# group -> groups it contains. Membership flows down: a member of `runtime` is a member of
# `engineering` and of `all-staff`. Nesting is where permission code most often goes wrong.
GROUP_TREE: dict[str, tuple[str, ...]] = {
    ALL_STAFF: (
        "engineering",
        "product",
        "design",
        "go-to-market",
        "support",
        "finance",
        "people",
        "leadership",
        "legal",
    ),
    "engineering": ("platform", "runtime", "ml", "infra", "sre", "security", "devex", "releases"),
    "go-to-market": ("sales", "partnerships", "marketing", "customer-success"),
    "customer-facing": ("support", "customer-success"),
}


def all_groups() -> tuple[str, ...]:
    """Every group the tree names, parents and children."""
    seen = set(GROUP_TREE)
    for kids in GROUP_TREE.values():
        seen.update(kids)
    return tuple(sorted(seen))


# Slack channel -> readers. A channel not listed (and every direct message) has no readers.
PUBLIC_CHANNELS = (
    "announcements",
    "all-hands",
    "general",
    "random",
    "help",
    "lunch-plans",
    "sports",
    "memes",
    "new-hires",
    "docs",
    "incidents",
    "postmortems",
    "architecture",
    "product",
    "design",
    "release-war-room",
    "eng",
)
CHANNEL_READERS: dict[str, tuple[str, ...]] = {
    **{c: (ALL_STAFF,) for c in PUBLIC_CHANNELS},
    **{
        c: ("engineering",)
        for c in (
            "eng-platform",
            "eng-runtime",
            "eng-ml",
            "eng-releases",
            "eng-infra",
            "eng-oncall",
            "eng-sre",
            "devex",
        )
    },
    "eng-security": ("security", "leadership"),
    "support": ("customer-facing", "sre"),
    "customer-success": ("customer-facing", "sales"),
    "sales": ("sales", "partnerships", "leadership"),
    "partnerships": ("partnerships", "sales", "leadership"),
    "marketing": ("marketing", "product", "sales"),
    "people-ops": ("people", "leadership"),
    "finance": ("finance", "leadership"),
    "vendors": ("finance", "leadership"),
}

# Wiki and Drive pages: the first class whose words appear in the title decides the readers.
TITLE_CLASSES: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    (
        "security",
        ("security", "authorization", "vulnerab", "secret", "pentest", "credential", "iam "),
        ("security", "leadership"),
    ),
    (
        "people",
        (
            "hiring",
            "interview",
            "offer letter",
            "compensation",
            "performance review",
            "headcount",
            "promotion",
            "1:1",
        ),
        ("people", "leadership"),
    ),
    (
        "finance",
        ("pricing", "budget", "revenue", "billing", "discount", "forecast", "invoice", "margin", " cost"),
        ("finance", "sales", "leadership"),
    ),
    ("legal", ("contract", "msa", "dpa", "legal", "compliance", "regulat"), ("legal", "leadership", "sales")),
    (
        "customer",
        ("customer", "tenant", "enterprise", "dedicated", "account", "onboarding"),
        ("customer-facing", "sales", "engineering"),
    ),
    (
        "operations",
        ("runbook", "incident", "rollback", "canary", "on-call", "oncall", "postmortem", "deploy"),
        ("engineering", "support"),
    ),
)
PERSONAL_DRIVE_WORDS = ("personal", "journal", "scratchpad", "notebook", "daylog", "scratch")

SOURCE_READERS: dict[str, tuple[str, ...]] = {
    "linear": ("engineering", "product", "design"),
    "github": ("engineering",),
    "jira": ("customer-facing", "engineering"),
    "hubspot": ("sales", "partnerships", "customer-success", "leadership"),
}
# Support ticket sections that are staff-only notes: never shown to customer success or sales.
JIRA_INTERNAL_SECTIONS = (
    "comments",
    "investigation_notes",
    "investigation",
    "logs",
    "root_cause",
    "internal_notes",
)
JIRA_INTERNAL_READERS = ("support", "engineering")

HEADER_LINE = re.compile(r"^\W{0,4}(?:From|To|Cc):([^\n]{0,2000})", re.M | re.I)
ONE_ADDRESS = re.compile(r"(^|[\s<])([\w.+-]+)@([\w.-]+)")


@dataclass(frozen=True)
class Grant:
    """One principal allowed to read one document at one scope."""

    kind: str  # "group" or "person"
    principal: str
    scope: str = "body"  # "body" or "internal"


def person_key(name: str | None, local: str) -> str:
    """One id per person: the display name when there is one, else the address's local part."""
    raw = name if name and name.strip() else re.sub(r"[._]+", " ", local)
    raw = re.sub(r"\(.*?\)", "", raw)
    return "p:" + re.sub(r"[^a-z ]", "", raw.lower()).strip().replace(" ", "-")


def email_participants(content: str) -> set[str]:
    """Internal people on any From, To or Cc line of an email or thread."""
    people: set[str] = set()
    content = content.replace("\\n", "\n")
    for line in HEADER_LINE.findall(content):
        for part in re.split(r"[,;]", line):
            m = ONE_ADDRESS.search(part)
            if not m or not m.group(3).lower().startswith("redwood"):
                continue
            name = part[: part.find("<")].rsplit(":", 1)[-1].strip(" \"'") if "<" in part else ""
            key = person_key("" if "@" in name else name, m.group(2))
            if key != "p:":
                people.add(key)
    return people


def meeting_attendees(content: str) -> set[str]:
    """Redwood people on a meeting's attendee line, by name (customers are left out)."""
    m = re.search(r"Attendees:\s*(.+)", content)
    if not m:
        return set()
    line = m.group(1).split("\\n")[0]
    people: set[str] = set()
    if "Redwood Inference:" in line:
        line = line.split("Redwood Inference:", 1)[1]
        for part in re.split(r"[;,]", line):
            if part.strip():
                people.add(person_key(part.strip(), ""))
        return people
    for part in re.split(r"[;,]", line):
        part = part.strip(" -")
        note = re.search(r"\((.*?)\)", part)
        if note and "redwood" in note.group(1).lower():
            people.add(person_key(part, ""))
    return people


def title_class(title: str) -> tuple[str, tuple[str, ...]] | None:
    """The first title class whose words appear in a wiki or Drive title."""
    t = " " + title.lower() + " "
    for name, words, readers in TITLE_CLASSES:
        if any(w in t for w in words):
            return name, readers
    return None


def seeded_share(doc_id: str, directory: list[str]) -> str | None:
    """About one Drive file in twenty is also shared with one named person, chosen by hash."""
    h = int(hashlib.sha256(("share:" + doc_id).encode()).hexdigest(), 16)
    if h % 20 != 0 or not directory:
        return None
    return directory[(h // 20) % len(directory)]


def grants_for(doc_id: str, source: str, title: str, content: str, directory: list[str]) -> list[Grant]:
    """Every grant one document gets under the rule. An empty list means nobody may read it."""
    groups = lambda names, scope="body": [Grant("group", g, scope) for g in names]  # noqa: E731
    if source == "slack":
        return groups(CHANNEL_READERS.get(title.strip(), ()))
    if source == "gmail":
        return [Grant("person", p) for p in sorted(email_participants(content))]
    if source == "fireflies":
        return [Grant("person", p) for p in sorted(meeting_attendees(content))]
    if source in SOURCE_READERS:
        out = groups(SOURCE_READERS[source])
        if source == "jira":
            out += groups(JIRA_INTERNAL_READERS, "internal")
        return out
    if source == "confluence":
        cls = title_class(title)
        return groups(cls[1] if cls else (ALL_STAFF,))
    if source == "google_drive":
        low = title.lower()
        if any(w in low for w in PERSONAL_DRIVE_WORDS):
            owner = re.match(r"^([A-Z][a-z]+(?: [A-Z][a-z]+)?)\s+[—-]", title)
            out = [Grant("person", person_key(owner.group(1), ""))] if owner else []
        else:
            cls = title_class(title)
            out = groups(cls[1] if cls else ("engineering", "product"))
        extra = seeded_share(doc_id, directory)
        if extra:
            out.append(Grant("person", extra))
        return out
    return []


def passage_level(source: str, section: str | None) -> str:
    """`internal` for staff-only sections of support tickets, `body` for everything else."""
    if source == "jira" and section and section.strip().lower() in JIRA_INTERNAL_SECTIONS:
        return "internal"
    return "body"
