"""The written permission rule and the independent second check: one admit and one deny per rule."""

from __future__ import annotations

import json

import pytest

from permsearch.access import Access
from permsearch.chunk import chunk
from permsearch.derive import UniqueIds
from permsearch.policy import email_participants, grants_for, meeting_attendees, passage_level
from permsearch.seats import SEATS, check_seats, team_of

DIRECTORY = ["p:alice-ng", "p:bob-ruiz", "p:maya-patel"]


def keys(gs):
    """Grants as comparable tuples."""
    return {(g.kind, g.principal, g.scope) for g in gs}


def test_public_channel_admits_all_staff():
    """A public channel is readable by all staff."""
    assert keys(grants_for("d", "slack", "general", "", DIRECTORY)) == {("group", "all-staff", "body")}


def test_private_channel_and_direct_messages_deny():
    """An unlisted channel or a direct message has no readers at all."""
    assert grants_for("d", "slack", "exec-offsite-2026", "", DIRECTORY) == []
    assert grants_for("d", "slack", "D0123", "", DIRECTORY) == []


def test_security_channel_is_narrow():
    """The security channel goes to security and leadership only."""
    assert {g.principal for g in grants_for("d", "slack", "eng-security", "", DIRECTORY)} == {
        "security",
        "leadership",
    }


def test_email_admits_internal_participants_only():
    """Internal people on From, To or Cc can read; outside addresses never become readers."""
    mail = (
        "From: Alyssa Chen <alyssa.chen@cascadefg.com>\nTo: Markus Klein <markus.klein@redwoodinference.com>\n"  # noqa: E501
        "Cc: Tom Becker <tom@cascadefg.com>, Rachel Kim <rachel.kim@redwoodinference.com>\nSubject: x\n"
    )
    assert email_participants(mail) == {"p:markus-klein", "p:rachel-kim"}


def test_email_with_escaped_newlines_and_bare_addresses():
    """Literal backslash n line breaks and bare addresses still parse."""
    mail = "From: sam.lee@redwoodinference.com\\nTo: ops@other.com\\nSubject: hi"
    assert email_participants(mail) == {"p:sam-lee"}


def test_email_with_no_internal_people_has_no_readers():
    """An email with no Redwood address is readable by nobody."""
    assert grants_for("d", "gmail", "t", "From: a@x.com\nTo: b@y.com\n", DIRECTORY) == []


def test_meeting_attendees_redwood_only():
    """Only Redwood attendees can read meeting notes."""
    notes = "Attendees: Maya Patel (Redwood AE); Sofia Alvarez (Tethys)\n"
    assert meeting_attendees(notes) == {"p:maya-patel"}


def test_meeting_with_no_attendee_line_denies():
    """Meeting notes with no attendee line have no readers."""
    assert grants_for("d", "fireflies", "t", "summary: x", DIRECTORY) == []


def test_wiki_title_classes():
    """A security title narrows the readers; an ordinary title goes to all staff."""
    assert {g.principal for g in grants_for("d", "confluence", "Pentest findings Q3", "", DIRECTORY)} == {
        "security",
        "leadership",
    }
    assert keys(grants_for("d", "confluence", "Team lunch schedule", "", DIRECTORY)) == {
        ("group", "all-staff", "body")
    }


def test_personal_drive_file_goes_to_owner_only_or_nobody():
    """A personal file is the owner's; with no owner in the title, nobody's (apart from a seeded share)."""
    owned = grants_for("abc", "google_drive", "Maya Patel — personal notes", "", [])
    assert keys(owned) == {("person", "p:maya-patel", "body")}
    assert grants_for("abc", "google_drive", "scratchpad", "", []) == []


def test_jira_internal_sections():
    """Staff only ticket sections are internal; the description is not."""
    assert passage_level("jira", "investigation_notes") == "internal"
    assert passage_level("jira", "description") == "body"
    assert passage_level("confluence", "comments") == "body"
    gs = keys(grants_for("d", "jira", "t", "", DIRECTORY))
    assert ("group", "support", "internal") in gs and ("group", "customer-success", "internal") not in gs


def test_unknown_source_denies():
    """A source the rule does not name has no readers."""
    assert grants_for("d", "dropbox", "t", "", DIRECTORY) == []


def test_unique_ids():
    """A repeated id gets a numbered suffix, in order."""
    u = UniqueIds()
    assert [u("a"), u("b"), u("a"), u("a")] == ["a", "b", "a~2", "a~3"]


def test_chunk_keeps_sections():
    """Passages stay inside their section and remember it."""
    parts = chunk("description:\nslow pool\n\ninternal_notes:\nroot cause is X")
    assert parts == [("description", "slow pool"), ("internal_notes", "root cause is X")]


def test_seats_name_real_groups():
    """Every seat names a group the tree has."""
    check_seats()


@pytest.fixture
def access(tmp_path):
    """A small company: nested groups, a deny, an internal section and a personal grant."""
    rows = [
        {"doc_id": "eng", "grants": [["group", "engineering", "body"]]},
        {"doc_id": "all", "grants": [["group", "all-staff", "body"]]},
        {
            "doc_id": "all-but-sales",
            "grants": [["group", "all-staff", "body"], ["group", "sales", "body", "deny"]],
        },
        {
            "doc_id": "ticket",
            "grants": [["group", "customer-facing", "body"], ["group", "support", "internal"]],
        },
        {"doc_id": "mine", "grants": [["person", "p:alice-ng", "body"]]},
        {"doc_id": "nobody", "grants": []},
    ]
    path = tmp_path / "g.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return Access(DIRECTORY, [path])


def test_nesting_admits_and_denies(access):
    """A runtime engineer reads engineering documents through nesting; a sales seat does not."""
    assert access.may_read("p:seat-runtime-eng", "eng")
    assert not access.may_read("p:seat-account-exec", "eng")


def test_deny_beats_allow(access):
    """An explicit deny wins over an all staff allow."""
    assert access.may_read("p:seat-runtime-eng", "all-but-sales")
    assert not access.may_read("p:seat-account-exec", "all-but-sales")


def test_internal_scope(access):
    """Support reads a ticket's internal notes; customer success reads only its body."""
    assert access.may_read("p:seat-support-agent", "ticket", "internal")
    assert access.may_read("p:seat-csm", "ticket", "body")
    assert not access.may_read("p:seat-csm", "ticket", "internal")


def test_ended_contractor_reads_nothing(access):
    """A contractor whose term ended has no groups left."""
    assert access.may_read("p:seat-contractor-active", "eng")
    assert not access.may_read("p:seat-contractor-ended", "eng")
    assert not access.may_read("p:seat-contractor-ended", "all")


def test_nobody_and_strangers_read_nothing(access):
    """No identity, an unknown person, and a document with no grants are all denied."""
    assert not access.may_read(None, "all")
    assert not access.may_read("p:not-in-company", "all")
    assert not access.may_read("p:seat-executive", "nobody")


def test_personal_grant(access):
    """A personal grant admits its person and nobody else."""
    assert access.may_read("p:alice-ng", "mine")
    assert not access.may_read("p:bob-ruiz", "mine")


def test_directory_people_have_one_team(access):
    """A directory person holds exactly their hashed team, its parents, and themselves."""
    team = team_of("p:bob-ruiz")
    assert "g:" + team in access.principals("p:bob-ruiz")
    assert "g:all-staff" in access.principals("p:bob-ruiz")
    assert {s.person for s in SEATS}.isdisjoint(DIRECTORY)
