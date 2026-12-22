# Adopted 2026-12-20 from lfpw@a3cecf1:dagspaces/historical_norms/party_linking_schema.py.
# d-NNNN ids are lfpw decisions (/share/ju/matt/lfpw/notebooks/decisions.jsonl).
# Field design by the user (d-0087, d-0088); Pydantic syntax written by Claude from it.
#   - pass 1 (MultipartyFlags): one result per flow, three booleans. No reasoning field.
#   - pass 2 (PartiesInvolved): one result per flow, three lists of BookNLP
#     character IDs. "ci_reciever_parties_involved" in the user's message is
#     spelled ci_recipient_parties_involved, as the column ci_recipient.
#   - both passes list the parties in the order sender, subject, recipient
#     (d-0089.3).
#   - reserved IDs (d-0093): NO_CANDIDATE (-1) an individual who is not among
#     the chunk candidates (d-0089.1, d-0093.1); GROUP (-2) a group referred to
#     as a group (d-0093.2); NARRATOR_READER (-3) the narrator or the reader,
#     only in a party string that contains "narrator" or "reader" (d-0093.3,
#     d-0093.4; single strings too, d-0095.1).
#   - a party string pass 1 marked single gets exactly one ID (d-0087): a
#     candidate, -1, -2 or (as above) -3. A multiparty string gets at least 2
#     entries (d-0088), each a candidate, -1, -2 or (as above) -3. A null party string
#     gets an empty list in pass 2 and a false flag in pass 1, without the
#     model choosing (d-0088, and d-0089.4 for pass 1). The decoding schemas
#     make anything else ungeneratable, and restrict IDs to the flow's chunk
#     candidates and the reserved IDs (d-0086).
#   - a multiparty list holds at most (candidates + 5) entries (d-0093.8). A
#     repeated ID is not a problem: a repeated candidate means the BookNLP
#     character covers more than one of the individuals, and the stage keeps
#     it once (d-0091.1, d-0091.2); a repeated reserved ID counts separate
#     individuals or groups and is kept (d-0093.5). The schema still asks for
#     two entries, so the model accounts for each individual (d-0091.4).
"""Schemas for the two party passes over the CI flows: multiparty flags, then BookNLP IDs."""

from __future__ import annotations

import copy
from collections.abc import Iterable
from typing import Any

from pydantic import BaseModel, Field

PARTIES = ("sender", "subject", "recipient")

# Reserved IDs (d-0093): an individual not among the chunk candidates; a group
# referred to as a group; the narrator or the reader (multiparty members only).
NO_CANDIDATE = -1
GROUP = -2
NARRATOR_READER_ID = -3
RESERVED_IDS = (NO_CANDIDATE, GROUP, NARRATOR_READER_ID)

# Entries a multiparty list may hold beyond one per candidate (d-0093.8).
EXTRA_MULTIPARTY_ENTRIES = 5


class MultipartyFlags(BaseModel):
    """Pass 1: whether each party string of a flow refers to several individuals."""

    is_ci_sender_multiparty: bool = Field(
        ...,
        description="True if ci_sender refers to two or more individuals, each individually, even if not "
                    "completely named (e.g., Mr. and Mrs. Bennet); false for a single party, including a "
                    "group referred to as a group",
    )
    is_ci_subject_multiparty: bool = Field(
        ...,
        description="As is_ci_sender_multiparty, for ci_subject",
    )
    is_ci_recipient_multiparty: bool = Field(
        ...,
        description="As is_ci_sender_multiparty, for ci_recipient",
    )


class PartiesInvolved(BaseModel):
    """Pass 2: the BookNLP character IDs each party string of a flow refers to."""

    ci_sender_parties_involved: list[int] = Field(
        ...,
        description="BookNLP character IDs of the individuals ci_sender refers to: one ID for a single "
                    "party, at least two for a multiparty one, none if absent; -1 an individual not among "
                    "the candidates, -2 a group referred to as a group, -3 the narrator or the reader",
    )
    ci_subject_parties_involved: list[int] = Field(
        ...,
        description="As ci_sender_parties_involved, for ci_subject",
    )
    ci_recipient_parties_involved: list[int] = Field(
        ...,
        description="As ci_sender_parties_involved, for ci_recipient",
    )


def flags_decoding_schema(null_parties: Iterable[str] = ()) -> dict[str, Any]:
    """Return the guided-decoding JSON schema for one flow's pass-1 call.

    Parameters
    ----------
    null_parties : iterable of str
        Parties (from ``PARTIES``) whose string is null; their flag is fixed false.

    Returns
    -------
    dict
        JSON schema of ``MultipartyFlags`` with the per-flow constraints.
    """
    schema = copy.deepcopy(MultipartyFlags.model_json_schema())
    for party in null_parties:
        schema["properties"][f"is_ci_{party}_multiparty"]["const"] = False
    return schema


def _allowed(party: str, candidates: list[int], narrator_parties: set[str]) -> list[int]:
    """The IDs a non-null party's list may hold (d-0086, d-0093, d-0095.1)."""
    return candidates + [NO_CANDIDATE, GROUP] + ([NARRATOR_READER_ID] if party in narrator_parties else [])


def parties_decoding_schema(flags: MultipartyFlags, candidate_ids: list[int],
                            null_parties: Iterable[str] = (),
                            narrator_parties: Iterable[str] = ()) -> dict[str, Any]:
    """Return the guided-decoding JSON schema for one flow's pass-2 call.

    Each list's items are limited to ``candidate_ids``, the BookNLP characters
    mentioned in the flow's chunk (d-0086), and the reserved IDs (d-0093). A
    single party holds exactly one ID (d-0087) and a multiparty party at
    least two entries (d-0088) and at most ``EXTRA_MULTIPARTY_ENTRIES`` more
    than there are candidates (d-0093.8); each is a candidate,
    ``NO_CANDIDATE``, ``GROUP`` or, in a party of ``narrator_parties``,
    ``NARRATOR_READER_ID`` (d-0093.1 to d-0093.4, d-0095.1). A null party
    holds none (d-0088).

    Parameters
    ----------
    flags : MultipartyFlags
        The flow's pass-1 output.
    candidate_ids : list of int
        BookNLP character IDs mentioned anywhere in the flow's chunk.
    null_parties : iterable of str
        Parties (from ``PARTIES``) whose string is null, or otherwise not sent.
    narrator_parties : iterable of str
        Parties whose string contains "narrator" or "reader".

    Returns
    -------
    dict
        JSON schema of ``PartiesInvolved`` with the per-flow constraints.
    """
    candidates = sorted(set(candidate_ids))
    null_parties = set(null_parties)
    narrator_parties = set(narrator_parties)
    schema = copy.deepcopy(PartiesInvolved.model_json_schema())
    for party in PARTIES:
        prop = schema["properties"][f"ci_{party}_parties_involved"]
        if party in null_parties:
            prop["items"] = {"type": "integer"}
            prop["maxItems"] = 0
        elif getattr(flags, f"is_ci_{party}_multiparty"):
            prop["items"] = {"type": "integer", "enum": _allowed(party, candidates, narrator_parties)}
            prop["minItems"] = 2
            # Bounds the list; a repeated candidate is collapsed by the stage (d-0091.2).
            prop["maxItems"] = len(candidates) + EXTRA_MULTIPARTY_ENTRIES
        else:
            prop["items"] = {"type": "integer", "enum": _allowed(party, candidates, narrator_parties)}
            prop["minItems"] = 1
            prop["maxItems"] = 1
    return schema


def check_parties(parties: PartiesInvolved, flags: MultipartyFlags, candidate_ids: list[int],
                  null_parties: Iterable[str] = (),
                  narrator_parties: Iterable[str] = ()) -> dict[str, list[str]]:
    """Return the d-0086/d-0087/d-0088 problems of one flow's pass-2 output, per party.

    A single party linked to ``NO_CANDIDATE`` is not a problem here; the
    stage flags it loudly (d-0086). Neither is a repeated ID in a multiparty
    list (d-0091.1); the stage keeps it once.

    Parameters
    ----------
    parties : PartiesInvolved
        The flow's pass-2 output.
    flags : MultipartyFlags
        The flow's pass-1 output.
    candidate_ids : list of int
        BookNLP character IDs mentioned anywhere in the flow's chunk.
    null_parties : iterable of str
        Parties (from ``PARTIES``) whose string is null, or otherwise not sent.
    narrator_parties : iterable of str
        As ``parties_decoding_schema``.

    Returns
    -------
    dict of str to list of str
        For each party with a problem, one message per problem: an ID outside
        the candidates and the reserved IDs it may hold, a null party with
        IDs, a single party with other than one ID, or a multiparty party with
        fewer than two entries. Parties without a problem are absent.
    """
    candidates = sorted(set(candidate_ids))
    null_parties = set(null_parties)
    narrator_parties = set(narrator_parties)
    problems: dict[str, list[str]] = {}
    for party in PARTIES:
        found = problems.setdefault(party, [])
        ids = getattr(parties, f"ci_{party}_parties_involved")
        if party in null_parties:
            if ids:
                found.append(f"ci_{party} is null but ci_{party}_parties_involved has {len(ids)} IDs")
            continue
        multiparty = getattr(flags, f"is_ci_{party}_multiparty")
        allowed = set(_allowed(party, candidates, narrator_parties))
        outside = [i for i in ids if i not in allowed]
        if outside:
            found.append(f"ci_{party}_parties_involved has IDs outside the chunk candidates "
                         f"and its reserved IDs: {outside}")
        if multiparty and len(ids) < 2:
            found.append(f"ci_{party} is multiparty but ci_{party}_parties_involved has {len(ids)} IDs")
        if not multiparty and len(ids) != 1:
            found.append(f"ci_{party} is single but ci_{party}_parties_involved has {len(ids)} IDs")
    return {party: found for party, found in problems.items() if found}
