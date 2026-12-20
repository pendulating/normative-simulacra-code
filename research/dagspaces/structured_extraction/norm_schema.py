# Adopted 2026-12-20 from lfpw@a3cecf1:dagspaces/historical_norms/norm_schema.py; it replaces
# the COLM 2026 version (tag colm-extraction-2026). "trawler" below is this repo;
# d-NNNN ids are lfpw's decisions (/share/ju/matt/lfpw/notebooks/decisions.jsonl).
# Ported from trawler@e7100b0:dagspaces/historical_norms/ci_schema.py (2026-10-12,
# d-0064): the norm reasoning-stage schemas (RazNormReasoning, RazNormReasoningList).
# Changes from trawler:
#   - RazNormReasoningList rejects has_prescriptive_content false with a non-empty
#     norms list and true with an empty one, and norm_reasoning_decoding_schema()
#     builds the guided-decoding schema that makes both combinations
#     ungeneratable (d-0066, as d-0013, d-0017, d-0025 for CI).
#   - norms has no length limit (trawler: max_length=10) and its description
#     drops "Provide up to 10 norms per chunk." (d-0066, as d-0036).
#   - a top-level free-text reasoning field, first, as in CIReasoningList (d-0077).
# The extraction-stage schemas (RazNormTuple, PrescriptiveNormExtraction,
# PrescriptiveNormExtractionResult), 2026-10-12. Changes from trawler:
#   - condition_of_application is a required key, no default (d-0071), and never
#     null (d-0076); its description drops "Null if the norm is unconditional."
#   - context takes CIReasoningEntry.context_identified's description (d-0076).
#   - norm_source and confidence_quant are removed (d-0071).
#   - information_flow_note is a required key, null exactly when
#     governs_information_flow is false; validated, and made ungeneratable
#     otherwise by norm_extraction_decoding_schema() (d-0071).
#   - each call is given one reasoning entry (d-0072), and
#     PrescriptiveNormExtractionResult holds the list of norms that entry
#     discusses, no maximum (d-0078, d-0079), possibly empty (d-0080).
#   - norm_articulation is kept (d-0076); its description is trawler's until the
#     user's wording. Guided decoding does not show field descriptions to the
#     model; the prompt is what it reads.
"""Raz norm reasoning- and extraction-stage schemas.

Pydantic models for the norm_reasoning and norm_extraction stage outputs, and
the JSON schemas used for guided decoding in both stages.
"""

from __future__ import annotations

import copy
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class RazNormReasoning(BaseModel):
    """Single reasoning entry for Raz norm identification."""

    original_text_snippet: str = Field(
        ...,
        description="The exact quote from the text containing the norm",
    )
    reasoning: str = Field(
        ...,
        description=(
            "Detailed reasoning through Raz's lens: norm subject, "
            "prescriptive element, norm act, condition of application, "
            "normative force, and societal context"
        ),
    )
    preliminary_normative_force: Literal[
        "obligatory", "prohibited", "permitted", "recommended", "discouraged"
    ] = Field(
        ...,
        description="Initial deontic classification of the norm",
    )
    governs_information_flow: bool = Field(
        ...,
        description=(
            "True if the norm's prescribed act regulates transmission, "
            "disclosure, concealment, or withholding of information "
            "between agents; false for non-informational conduct norms"
        ),
    )


class RazNormReasoningList(BaseModel):
    """Top-level reasoning output for Raz norm identification.

    The ``reasoning`` field is placed first so that guided decoding produces
    the overall assessment before the norms list, as in ``CIReasoningList``
    (d-0077).
    """

    # d-0077: the user's description.
    reasoning: str = Field(
        ...,
        description=(
            "Overall reasoning about the passage. Explains what the text describes "
            "and whether it contains or implies societal norms. If no norms are "
            "identified, explain why..."
        ),
    )
    norms: list[RazNormReasoning] = Field(
        ...,
        description=(
            "Norms identified in the text. "
            "Output an empty array [] if no prescriptive norms are found."
        ),
    )
    has_prescriptive_content: bool = Field(
        ...,
        description=(
            "Whether the text contains any prescriptive statements — "
            "norms about what agents ought or ought not to do"
        ),
    )

    @model_validator(mode="after")
    def _content_matches_norms(self) -> RazNormReasoningList:
        # d-0066: false requires an empty norms list; true requires at least one norm.
        if not self.has_prescriptive_content and self.norms:
            raise ValueError(
                f"has_prescriptive_content is false but norms has {len(self.norms)} entries (d-0066)"
            )
        if self.has_prescriptive_content and not self.norms:
            raise ValueError("has_prescriptive_content is true but norms is empty (d-0066)")
        return self


def norm_reasoning_decoding_schema() -> dict[str, Any]:
    """Return the guided-decoding JSON schema for the norm_reasoning stage.

    The schema is the union of two object schemas with the same properties and
    property order as ``RazNormReasoningList``: one with ``norms`` holding at
    least one item and ``has_prescriptive_content`` fixed to true, and one with
    ``norms`` limited to zero items and ``has_prescriptive_content`` fixed to
    false. ``norms`` precedes ``has_prescriptive_content``, so under constrained
    decoding the generated list decides the flag (d-0066).

    Returns
    -------
    dict
        JSON schema with top-level ``anyOf`` and the shared ``$defs``.
    """
    base = RazNormReasoningList.model_json_schema()
    defs = base.pop("$defs", {})

    def _branch(content: bool) -> dict[str, Any]:
        branch = copy.deepcopy(base)
        branch.pop("title", None)
        branch.pop("description", None)
        props = branch["properties"]
        props["has_prescriptive_content"]["const"] = content
        if content:
            props["norms"]["minItems"] = 1
        else:
            props["norms"]["maxItems"] = 0
        return branch

    return {"$defs": defs, "anyOf": [_branch(True), _branch(False)]}


class RazNormTuple(BaseModel):
    """Raz's 4-component anatomy of a norm."""

    prescriptive_element: str = Field(
        ...,
        description=(
            "The deontic 'ought': the sense in which the action is prescribed, "
            "prohibited, or permitted (e.g., 'must', 'must not', 'shall', "
            "'is forbidden to', 'ought to')"
        ),
    )
    norm_subject: str = Field(
        ...,
        description=(
            "The social role or class of persons upon whom the obligation falls. "
            "MUST be a social role, NEVER a named character. "
            "Examples: 'a gentleman', 'an unmarried woman of marriageable age', "
            "'a parent', 'a host', 'a servant in a gentleman's household'. "
            "NEVER use character names like 'Elizabeth', 'Mr. Darcy', 'Mrs. Bennet'."
        ),
    )
    norm_act: str = Field(
        ...,
        description=(
            "The generalizable action prescribed or proscribed, stated as a verb "
            "phrase. Must describe a recurring type of action, not a one-time plot "
            "event. Examples: 'receive a proposal with courtesy', 'call on new "
            "neighbors', 'supervise the social conduct of one's unmarried daughters'. "
            "NEVER reference specific characters or scene-specific plot events."
        ),
    )
    act_polarity: Literal["performing", "refraining"] = Field(
        ...,
        description=(
            "Whether norm_act names the regulated action itself ('performing') "
            "or names the WITHHOLDING of it ('refraining'). This describes how "
            "the act is PHRASED and is INDEPENDENT of normative_force — the same "
            "expectation can be written either way: 'discuss a family's finances' "
            "+ prohibited, OR 'refrain from discussing a family's finances' + "
            "obligatory. Required to derive whether the underlying information "
            "flow is appropriate: a norm that obliges REFRAINING from a "
            "disclosure makes that disclosure INappropriate, not appropriate "
            "(added 2026-07-25 — without it, force->appropriateness silently "
            "inverts the gold on refraining-phrased acts). Tag what was actually "
            "written in norm_act."
        ),
    )
    # d-0071: a required key (trawler: default None). d-0076: never null; a norm
    # the model believes ubiquitous gets 'ubiquitous' or 'universal'.
    condition_of_application: str = Field(
        ...,
        description=(
            "The recurring social circumstances under which the norm applies. "
            "Must describe a situation that could arise across multiple scenes, "
            "families, or social occasions — not a scene-specific plot event. "
            "Examples: 'at a formal social gathering', 'when receiving a proposal "
            "of marriage', 'while a guest is convalescing in one's household'."
        ),
    )


class PrescriptiveNormExtraction(BaseModel):
    """A single extracted norm, with metadata."""

    norm: RazNormTuple
    # d-0076: CIReasoningEntry.context_identified's description.
    context: str = Field(
        ...,
        description="The societal context or sphere of life (e.g., courtship, family, legal, commerce, social etiquette)",
    )
    normative_force: Literal[
        "obligatory", "prohibited", "permitted", "recommended", "discouraged"
    ] = Field(
        ...,
        description="Deontic classification of the norm",
    )
    norm_articulation: str = Field(
        ...,
        description=(
            "The norm stated as a complete sentence, as the tradition itself "
            "would articulate it"
        ),
    )
    governs_information_flow: bool = Field(
        ...,
        description=(
            "True if the prescribed act regulates transmission, disclosure, "
            "concealment, or withholding of information between agents"
        ),
    )
    # d-0071: a required key, null exactly when governs_information_flow is false.
    information_flow_note: str | None = Field(
        ...,
        description=(
            "If governs_information_flow is true, a brief CI-vocabulary "
            "description of the flow the norm constrains (sender, recipient, "
            "information type). Null otherwise."
        ),
    )
    confidence_qual: Literal[
        "very_uncertain", "uncertain", "somewhat_certain", "certain", "very_certain"
    ] = Field(
        ...,
        description="Qualitative extraction confidence (5-point Likert)",
    )

    @model_validator(mode="after")
    def _note_matches_flag(self) -> PrescriptiveNormExtraction:
        # d-0071: the note is null exactly when the flag is false.
        if self.governs_information_flow and self.information_flow_note is None:
            raise ValueError("governs_information_flow is true but information_flow_note is null (d-0071)")
        if not self.governs_information_flow and self.information_flow_note is not None:
            raise ValueError("governs_information_flow is false but information_flow_note is set (d-0071)")
        return self


class PrescriptiveNormExtractionResult(BaseModel):
    """Top-level extraction output for the norms of one reasoning entry.

    Each extraction call receives one reasoning entry (d-0072) and returns
    every norm that entry discusses, with no maximum (d-0078, d-0079). The
    list may be empty when the model drops the norm it was given (d-0080).
    """

    norms: list[PrescriptiveNormExtraction] = Field(
        ...,
        description="All extracted norms (Raz anatomy) from the text",
    )


def norm_extraction_decoding_schema() -> dict[str, Any]:
    """Return the guided-decoding JSON schema for the norm_extraction stage.

    ``PrescriptiveNormExtraction`` becomes the union of two object schemas with
    its properties and property order: one with ``governs_information_flow``
    fixed to true and ``information_flow_note`` a string, and one with the flag
    fixed to false and the note fixed to null. The flag precedes the note, so
    under constrained decoding the flag decides the note (d-0071).

    Returns
    -------
    dict
        JSON schema of ``PrescriptiveNormExtractionResult`` (``norms`` with no
        length bounds, d-0079, d-0080) with the ``PrescriptiveNormExtraction``
        definition replaced by an ``anyOf``.
    """
    schema = PrescriptiveNormExtractionResult.model_json_schema()
    base = schema["$defs"]["PrescriptiveNormExtraction"]

    def _branch(flow: bool) -> dict[str, Any]:
        branch = copy.deepcopy(base)
        branch.pop("title", None)
        branch.pop("description", None)
        props = branch["properties"]
        props["governs_information_flow"]["const"] = flow
        note = props["information_flow_note"]
        note.pop("anyOf", None)
        note.pop("default", None)
        if flow:
            note["type"] = "string"
        else:
            note["type"] = "null"
        return branch

    schema["$defs"]["PrescriptiveNormExtraction"] = {"anyOf": [_branch(True), _branch(False)]}
    return schema
