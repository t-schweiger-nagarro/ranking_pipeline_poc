"""Mentor matching API: sensitive-info filtering, profile extraction, and mentor ranking.

Two workflows, both called from the user's web app via the Workflows API:

- ``structure_profile``: filters free text against an exclusion list (medical,
  psychological, personal information by default), then extracts a structured
  profile for a mentee or a mentor.
- ``match_mentors``: takes one structured mentee profile and structured mentor
  profiles, applies hard filters (languages, explicit constraints), shortlists
  by embedding similarity, and returns ranked matches with rationales.

Explicit constraints are never part of similarity scoring; they are applied only
as a hard filter, and each filtered-out mentor carries the reason.
"""

from datetime import timedelta
from typing import Literal

import mistralai.workflows as workflows
from mistralai.workflows import activity
from mistralai.workflows.plugins.mistralai import (
    ChatCompletionRequest,
    MistralEmbeddingsParams,
    SystemMessage,
    UserMessage,
    chat_parse_to_model,
    mistralai_embeddings,
)
from pydantic import BaseModel, Field

FILTER_MODEL = "mistral-small-latest"
EXTRACT_MODEL = "mistral-small-latest"
CONSTRAINT_MODEL = "mistral-small-latest"
SCORE_MODEL = "mistral-medium-latest"
EMBED_MODEL = "mistral-embed"

LLM_TIMEOUT = timedelta(seconds=120)
EMBED_TIMEOUT = timedelta(seconds=120)
EMBED_BATCH_SIZE = 64

DEFAULT_EXCLUSION_LIST = [
    "medical information",
    "psychological information",
    "personal information",
]


class RemovedItem(BaseModel):
    category: str = Field(description="The exclusion category the excerpt belongs to")
    excerpt: str = Field(description="The original text that was removed")


class FilterResult(BaseModel):
    cleaned_text: str = Field(
        description="The full text with excluded information removed"
    )
    removed: list[RemovedItem] = Field(default_factory=list)


class MenteeProfile(BaseModel):
    goals: list[str] = Field(default_factory=list)
    skills_wanted: list[str] = Field(default_factory=list)
    preferred_mentor_traits: list[str] = Field(default_factory=list)
    explicit_constraints: list[str] = Field(default_factory=list)
    language: list[str] = Field(default_factory=list, description="ISO 639-1 codes")


class MentorProfile(BaseModel):
    offers: list[str] = Field(default_factory=list)
    skills_offered: list[str] = Field(default_factory=list)
    experience_traits: list[str] = Field(default_factory=list)
    explicit_constraints: list[str] = Field(default_factory=list)
    language: list[str] = Field(default_factory=list, description="ISO 639-1 codes")


class StructureInput(BaseModel):
    role: Literal["mentee", "mentor"]
    free_text: str
    exclusion_list: list[str] = Field(
        default_factory=lambda: list(DEFAULT_EXCLUSION_LIST)
    )


class StructureOutput(BaseModel):
    cleaned_text: str
    removed: list[RemovedItem]
    role: Literal["mentee", "mentor"]
    mentee_profile: MenteeProfile | None = None
    mentor_profile: MentorProfile | None = None


class ExtractedProfile(BaseModel):
    role: Literal["mentee", "mentor"]
    mentee: MenteeProfile | None = None
    mentor: MentorProfile | None = None


class FilterParams(BaseModel):
    free_text: str
    exclusion_list: list[str]


class ExtractParams(BaseModel):
    role: Literal["mentee", "mentor"]
    cleaned_text: str


class ConstraintCheckEntry(BaseModel):
    mentor_index: int
    violated: bool
    reason: str


class ConstraintCheckResult(BaseModel):
    entries: list[ConstraintCheckEntry]


class ConstraintCheckParams(BaseModel):
    mentee: MenteeProfile
    mentors: list[MentorProfile]


class EmbedParams(BaseModel):
    texts: list[str]


class ScoreParams(BaseModel):
    mentee: MenteeProfile
    candidates: list[MentorProfile]
    similarities: list[float]


class MatchEntry(BaseModel):
    mentor_index: int
    score: float = Field(ge=0, le=100, description="Fit score from 0 to 100")
    rationale: str


class ScoreResult(BaseModel):
    matches: list[MatchEntry]


class FilteredOut(BaseModel):
    mentor_index: int
    reason: str


class MatchInput(BaseModel):
    mentee: MenteeProfile
    mentors: list[MentorProfile]
    top_k: int = 5
    apply_constraints: bool = True
    shortlist_size: int = 20


class MatchOutput(BaseModel):
    matches: list[MatchEntry]
    filtered_out: list[FilteredOut]


FILTER_SYSTEM_PROMPT = """You are a data-minimization assistant for a mentoring program.
You receive free text written by a program participant and a list of exclusion categories.
Remove from the text every piece of information that falls into any exclusion category.
Rewrite the text so it stays fluent and complete: keep everything that is not excluded,
in the participant's own words where possible.
Preserve statements about what the participant wants to achieve, wants to learn, or seeks
in a mentor, even when they mention protected attributes as a preference for the mentor
(for example "prefers a female mentor"): that is a requirement about the other party,
not excluded information about the participant.
In `removed`, list every removal with its category (one of the given categories, or
"other-sensitive" when it clearly belongs to none of them) and the original excerpt.
If nothing must be removed, return the text unchanged with an empty `removed` list."""


def _mentee_extract_prompt(cleaned_text: str) -> str:
    return f"""Extract a structured profile from the text below. Use only information
present in the text: never invent goals, skills or constraints. Return an empty list
for anything absent. Keep each item a short noun phrase.

- goals: what the person wants to achieve
- skills_wanted: skills they want to learn or improve
- preferred_mentor_traits: what they look for in a mentor (background, experience, style)
- explicit_constraints: hard requirements the mentor must satisfy (for example a
  department, seniority, availability, or a protected-attribute preference)
- language: the ISO 639-1 codes of every language the person can communicate in
  (for example ["de", "en"]); derive them from the text and named languages only

Text:
{cleaned_text}"""


def _mentor_extract_prompt(cleaned_text: str) -> str:
    return f"""Extract a structured profile from the text below, written by a mentor.
Use only information present in the text: never invent offers, skills or constraints.
Return an empty list for anything absent. Keep each item a short noun phrase.

- offers: topics and areas the mentor can mentor on
- skills_offered: skills the mentor can teach or coach
- experience_traits: relevant experience, background and traits the mentor brings
- explicit_constraints: hard restrictions on who they mentor (for example a
  department, seniority, availability, or any preference about the mentee)
- language: the ISO 639-1 codes of every language the mentor can communicate in
  (for example ["de", "en"]); derive them from the text and named languages only

Text:
{cleaned_text}"""


CONSTRAINT_SYSTEM_PROMPT = """You check hard constraints in a mentor matching program.
You receive a mentee profile, candidate mentor profiles, and constraints. For each
candidate, evaluate two directions:
1. Each mentee `explicit_constraints` item against the mentor profile.
2. Each mentor `explicit_constraints` item against the mentee profile.
A candidate is `violated` only when a constraint clearly cannot be satisfied, for example
a language the other party does not speak, or a protected-attribute preference the other
party does not match. When a constraint is ambiguous or the profiles do not say, set
`violated` to false and mention it in the reason. Return one entry per candidate."""


SCORE_SYSTEM_PROMPT = """You score mentor-mentee fit for a mentoring program.
You receive a mentee profile, candidate mentor profiles, and their embedding-similarity
to the mentee. For each candidate, judge how well the mentor's offers, skills and
experience cover the mentee's goals, skills_wanted and preferred_mentor_traits, and give:
- score: 0 to 100, where 100 is an excellent all-round fit
- rationale: one or two sentences naming the strongest overlaps and the main gaps
Only use the given profiles; never invent qualifications. Return the full candidate list."""


def _profile_text(profile: MenteeProfile | MentorProfile) -> str:
    return "; ".join(
        part
        for part in (
            ", ".join(field)
            for field in (
                profile.goals if isinstance(profile, MenteeProfile) else profile.offers,
                profile.skills_wanted
                if isinstance(profile, MenteeProfile)
                else profile.skills_offered,
                profile.preferred_mentor_traits
                if isinstance(profile, MenteeProfile)
                else profile.experience_traits,
                profile.language,
            )
        )
        if part
    )


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(y * y for y in b) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


@activity(start_to_close_timeout=LLM_TIMEOUT)
async def filter_sensitive_info(params: FilterParams) -> FilterResult:
    request = ChatCompletionRequest(
        model=FILTER_MODEL,
        messages=[
            SystemMessage(content=FILTER_SYSTEM_PROMPT),
            UserMessage(
                content=f"Exclusion categories: {', '.join(params.exclusion_list)}\n\n"
                f"Text:\n{params.free_text}"
            ),
        ],
        temperature=0,
    )
    return await chat_parse_to_model(FilterResult, request)


@activity(start_to_close_timeout=LLM_TIMEOUT)
async def extract_profile(params: ExtractParams) -> ExtractedProfile:
    request = ChatCompletionRequest(
        model=EXTRACT_MODEL,
        messages=[
            UserMessage(
                content=(
                    _mentee_extract_prompt(params.cleaned_text)
                    if params.role == "mentee"
                    else _mentor_extract_prompt(params.cleaned_text)
                )
            )
        ],
        temperature=0,
    )
    if params.role == "mentee":
        mentee = await chat_parse_to_model(MenteeProfile, request)
        return ExtractedProfile(role="mentee", mentee=mentee)
    mentor = await chat_parse_to_model(MentorProfile, request)
    return ExtractedProfile(role="mentor", mentor=mentor)


@activity(start_to_close_timeout=LLM_TIMEOUT)
async def check_constraints(params: ConstraintCheckParams) -> ConstraintCheckResult:
    request = ChatCompletionRequest(
        model=CONSTRAINT_MODEL,
        messages=[
            SystemMessage(content=CONSTRAINT_SYSTEM_PROMPT),
            UserMessage(
                content=(
                    f"Mentee profile:\n{params.mentee.model_dump_json()}\n\n"
                    f"Candidate mentors (with index):\n"
                    f"{chr(10).join(f'{i}: {m.model_dump_json()}' for i, m in enumerate(params.mentors))}"
                )
            ),
        ],
        temperature=0,
    )
    return await chat_parse_to_model(ConstraintCheckResult, request)


@activity(start_to_close_timeout=EMBED_TIMEOUT)
async def embed_texts(params: EmbedParams) -> list[list[float]]:
    vectors: list[list[float]] = []
    for start in range(0, len(params.texts), EMBED_BATCH_SIZE):
        batch = params.texts[start : start + EMBED_BATCH_SIZE]
        response = await mistralai_embeddings(
            MistralEmbeddingsParams(model=EMBED_MODEL, inputs=batch)
        )
        vectors.extend(item.embedding for item in response.data)
    return vectors


@activity(start_to_close_timeout=LLM_TIMEOUT)
async def score_candidates(params: ScoreParams) -> ScoreResult:
    request = ChatCompletionRequest(
        model=SCORE_MODEL,
        messages=[
            SystemMessage(content=SCORE_SYSTEM_PROMPT),
            UserMessage(
                content=(
                    f"Mentee profile:\n{params.mentee.model_dump_json()}\n\n"
                    f"Candidates (with index and embedding similarity):\n"
                    + "\n".join(
                        f"{i}: similarity={sim:.3f} {m.model_dump_json()}"
                        for i, (m, sim) in enumerate(
                            zip(params.candidates, params.similarities, strict=True)
                        )
                    )
                    + f"\n\nReturn a score and rationale for every candidate index 0 to "
                    f"{len(params.candidates) - 1}."
                )
            ),
        ],
        temperature=0,
    )
    return await chat_parse_to_model(ScoreResult, request)


@workflows.workflow.define(name="structure_profile")
class StructureProfileWorkflow:
    @workflows.workflow.entrypoint
    async def run(self, params: StructureInput) -> StructureOutput:
        filtered = await filter_sensitive_info(
            FilterParams(
                free_text=params.free_text, exclusion_list=params.exclusion_list
            )
        )
        extracted = await extract_profile(
            ExtractParams(role=params.role, cleaned_text=filtered.cleaned_text)
        )
        return StructureOutput(
            cleaned_text=filtered.cleaned_text,
            removed=filtered.removed,
            role=params.role,
            mentee_profile=extracted.mentee,
            mentor_profile=extracted.mentor,
        )


@workflows.workflow.define(name="match_mentors")
class MatchMentorsWorkflow:
    @workflows.workflow.entrypoint
    async def run(self, params: MatchInput) -> MatchOutput:
        filtered_out: list[FilteredOut] = []
        candidates: list[tuple[int, MentorProfile]] = []
        for index, mentor in enumerate(params.mentors):
            if _languages_compatible(params.mentee.language, mentor.language):
                candidates.append((index, mentor))
            else:
                filtered_out.append(
                    FilteredOut(
                        mentor_index=index, reason="no common language with the mentee"
                    )
                )

        if not candidates:
            return MatchOutput(matches=[], filtered_out=filtered_out)

        vectors = await embed_texts(
            EmbedParams(
                texts=[_profile_text(params.mentee)]
                + [_profile_text(mentor) for _, mentor in candidates]
            )
        )
        mentee_vector = vectors[0]
        mentor_vectors = vectors[1:]

        ranked = sorted(
            (
                (index, mentor, _cosine(mentee_vector, vector))
                for (index, mentor), vector in zip(
                    candidates, mentor_vectors, strict=True
                )
            ),
            key=lambda item: item[2],
            reverse=True,
        )
        shortlist = ranked[: params.shortlist_size]
        beyond = ranked[params.shortlist_size :]

        if params.apply_constraints:
            checks = await check_constraints(
                ConstraintCheckParams(
                    mentee=params.mentee,
                    mentors=[mentor for _, mentor, _ in shortlist],
                )
            )
            violations = {
                e.mentor_index: e.reason for e in checks.entries if e.violated
            }
            for original_index, mentor, _ in shortlist:
                if original_index in violations:
                    filtered_out.append(
                        FilteredOut(
                            mentor_index=original_index,
                            reason=f"constraint violated: {violations[original_index]}",
                        )
                    )
            shortlist = [
                (index, mentor, sim)
                for index, mentor, sim in shortlist
                if index not in violations
            ]

        for index, _, sim in beyond:
            filtered_out.append(
                FilteredOut(
                    mentor_index=index,
                    reason=f"not in top {params.shortlist_size} by similarity (similarity {sim:.3f})",
                )
            )

        if not shortlist:
            return MatchOutput(matches=[], filtered_out=filtered_out)

        scored = await score_candidates(
            ScoreParams(
                mentee=params.mentee,
                candidates=[mentor for _, mentor, _ in shortlist],
                similarities=[sim for _, _, sim in shortlist],
            )
        )
        matches = sorted(scored.matches, key=lambda entry: entry.score, reverse=True)
        remapped = [
            MatchEntry(
                mentor_index=shortlist[entry.mentor_index][0],
                score=entry.score,
                rationale=entry.rationale,
            )
            for entry in matches[: params.top_k]
        ]
        return MatchOutput(matches=remapped, filtered_out=filtered_out)


def _languages_compatible(
    mentee_languages: list[str], mentor_languages: list[str]
) -> bool:
    if not mentee_languages or not mentor_languages:
        return True
    mentee = {lang.strip().lower() for lang in mentee_languages}
    mentor = {lang.strip().lower() for lang in mentor_languages}
    return bool(mentee & mentor)
