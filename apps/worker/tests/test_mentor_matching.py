"""Tests for the mentor matching workflows.

The Mistral plugin activities are replaced by same-named fakes registered on the
test worker: a workflow resolves activities by name, so the fakes intercept every
call and no network access happens.
"""

import ast
import asyncio
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import mistralai.workflows as workflows
from mistralai.workflows import activity
from mistralai.workflows.testing import create_test_worker

from worker.workflows import mentor_matching
from worker.workflows.mentor_matching import (
    ConstraintCheckEntry,
    ConstraintCheckParams,
    ConstraintCheckResult,
    EmbedParams,
    embed_texts,
    ExtractedProfile,
    ExtractParams,
    FilterParams,
    FilterResult,
    MatchEntry,
    MatchInput,
    MatchMentorsWorkflow,
    MenteeProfile,
    MentorProfile,
    RemovedItem,
    ScoreParams,
    ScoreResult,
    StructureInput,
    StructureProfileWorkflow,
    _cosine,
    _languages_compatible,
    _profile_text,
)

WORKFLOW_EXECUTION_TIMEOUT = timedelta(seconds=10)
CALL_TIMEOUT = 15
TASK_QUEUE = "test-task-queue"


class FakeHandlers:
    """Per-test behavior for the faked activities."""

    filter_result: FilterResult | None = None
    extract_result: object | None = None
    vectors: list[list[float]] | None = None
    constraint_entries: list[ConstraintCheckEntry] | None = None
    scores: list[MatchEntry] | None = None
    embed_batches: list[int] = []
    forbid: set[str] = set()

    @classmethod
    def reset(cls) -> None:
        cls.filter_result = None
        cls.extract_result = None
        cls.vectors = None
        cls.constraint_entries = None
        cls.scores = None
        cls.embed_batches = []
        cls.forbid = set()

    @classmethod
    def ensure_not_called(cls, *activity_names: str) -> None:
        cls.forbid = set(activity_names)


@activity(name="filter_sensitive_info", start_to_close_timeout=timedelta(seconds=5))
async def fake_filter_sensitive_info(params: FilterParams) -> FilterResult:
    if "filter_sensitive_info" in FakeHandlers.forbid:
        raise AssertionError("filter_sensitive_info must not run")
    return FakeHandlers.filter_result or FilterResult(
        cleaned_text=params.free_text, removed=[]
    )


@activity(name="extract_profile", start_to_close_timeout=timedelta(seconds=5))
async def fake_extract_profile(params: ExtractParams) -> ExtractedProfile:
    if "extract_profile" in FakeHandlers.forbid:
        raise AssertionError("extract_profile must not run")
    return FakeHandlers.extract_result


@activity(name="check_constraints", start_to_close_timeout=timedelta(seconds=5))
async def fake_check_constraints(
    params: ConstraintCheckParams,
) -> ConstraintCheckResult:
    if "check_constraints" in FakeHandlers.forbid:
        raise AssertionError("check_constraints must not run")
    return ConstraintCheckResult(entries=FakeHandlers.constraint_entries or [])


@activity(name="embed_texts", start_to_close_timeout=timedelta(seconds=5))
async def fake_embed_texts(params: EmbedParams) -> list[list[float]]:
    if "embed_texts" in FakeHandlers.forbid:
        raise AssertionError("embed_texts must not run")
    FakeHandlers.embed_batches.append(len(params.texts))
    if FakeHandlers.vectors is not None:
        return FakeHandlers.vectors[: len(params.texts)]
    return [[1.0, 0.0] for _ in params.texts]


@activity(name="score_candidates", start_to_close_timeout=timedelta(seconds=5))
async def fake_score_candidates(params: ScoreParams) -> ScoreResult:
    if "score_candidates" in FakeHandlers.forbid:
        raise AssertionError("score_candidates must not run")
    return ScoreResult(matches=FakeHandlers.scores or [])


ALL_FAKES = [
    fake_filter_sensitive_info,
    fake_extract_profile,
    fake_check_constraints,
    fake_embed_texts,
    fake_score_candidates,
]


def _find_workflow_decorated_classes() -> set[str]:
    found: set[str] = set()
    workflows_dir = Path(__file__).parent.parent / "src/worker/workflows/"
    for py_file in workflows_dir.rglob("*.py"):
        if py_file.name == "__init__.py":
            continue
        tree = ast.parse(py_file.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                for decorator in node.decorator_list:
                    target = (
                        decorator.func if isinstance(decorator, ast.Call) else decorator
                    )
                    chain: list[str] = []
                    while isinstance(target, ast.Attribute):
                        chain.append(target.attr)
                        target = target.value
                    if isinstance(target, ast.Name):
                        chain.append(target.id)
                    if chain == ["define", "workflow", "workflows"]:
                        found.add(node.name)
    return found


def test_all_workflow_classes_are_discovered() -> None:
    decorated = _find_workflow_decorated_classes()
    discovered = workflows.discover_all_workflows_in_package("worker.workflows")
    missing = decorated - {cls.__name__ for cls in discovered}
    assert not missing, f"Workflow classes not discovered by the worker: {missing}"


async def _start_workflow(worker_client, name: str, params, workflow_id: str):
    handle = await worker_client.start_workflow(
        name,
        params.model_dump(),
        id=workflow_id,
        task_queue=TASK_QUEUE,
        execution_timeout=WORKFLOW_EXECUTION_TIMEOUT,
    )
    return await asyncio.wait_for(handle.result(), timeout=CALL_TIMEOUT)


async def test_structure_mentee_returns_filtered_text_and_profile(temporal_env) -> None:
    FakeHandlers.reset()
    FakeHandlers.filter_result = FilterResult(
        cleaned_text="I want to move from engineering to product management.",
        removed=[
            RemovedItem(category="medical information", excerpt="my chronic illness")
        ],
    )
    FakeHandlers.extract_result = ExtractedProfile(
        role="mentee",
        mentee=MenteeProfile(
            goals=["career change"],
            skills_wanted=["stakeholder management"],
            language=["de", "en"],
        ),
    )
    async with create_test_worker(
        temporal_env, workflows=[StructureProfileWorkflow], activities=ALL_FAKES
    ):
        result = await _start_workflow(
            temporal_env.client,
            "structure_profile",
            StructureInput(
                role="mentee",
                free_text=(
                    "I want to move from engineering to product management. "
                    "My chronic illness makes office work hard."
                ),
            ),
            "test-structure-mentee",
        )
    assert result["cleaned_text"].startswith("I want to move")
    assert result["removed"][0]["category"] == "medical information"
    assert result["role"] == "mentee"
    assert result["mentee_profile"]["goals"] == ["career change"]
    assert result["mentee_profile"]["language"] == ["de", "en"]
    assert result["mentor_profile"] is None


async def test_structure_mentor_returns_mentor_profile(temporal_env) -> None:
    FakeHandlers.reset()
    FakeHandlers.extract_result = ExtractedProfile(
        role="mentor",
        mentor=MentorProfile(
            offers=["product management"],
            skills_offered=["stakeholder management"],
            language=["en"],
        ),
    )
    async with create_test_worker(
        temporal_env, workflows=[StructureProfileWorkflow], activities=ALL_FAKES
    ):
        result = await _start_workflow(
            temporal_env.client,
            "structure_profile",
            StructureInput(
                role="mentor",
                free_text="I have led product teams for ten years and enjoy coaching.",
            ),
            "test-structure-mentor",
        )
    assert result["role"] == "mentor"
    assert result["mentor_profile"]["offers"] == ["product management"]
    assert result["mentee_profile"] is None


def _mentor(index: int, **overrides) -> MentorProfile:
    defaults = {
        "offers": [f"topic {index}"],
        "skills_offered": [f"skill {index}"],
        "language": ["en"],
    }
    defaults.update(overrides)
    return MentorProfile(**defaults)


def _mentee(**overrides) -> MenteeProfile:
    defaults = {"goals": ["grow into leadership"], "language": ["en"]}
    defaults.update(overrides)
    return MenteeProfile(**defaults)


async def _run_match(temporal_env, params: MatchInput) -> dict:
    async with create_test_worker(
        temporal_env, workflows=[MatchMentorsWorkflow], activities=ALL_FAKES
    ):
        return await _start_workflow(
            temporal_env.client, "match_mentors", params, "test-match"
        )


async def test_match_filters_out_mentors_without_common_language(temporal_env) -> None:
    FakeHandlers.reset()
    FakeHandlers.scores = [MatchEntry(mentor_index=0, score=60.0, rationale="fit")]
    params = MatchInput(
        mentee=_mentee(language=["en"]),
        mentors=[_mentor(0, language=["de"]), _mentor(1, language=["en", "de"])],
    )
    result = await _run_match(temporal_env, params)
    assert [entry["mentor_index"] for entry in result["filtered_out"]] == [0]
    assert "language" in result["filtered_out"][0]["reason"]
    assert result["matches"][0]["mentor_index"] == 1


async def test_match_filters_out_violated_constraints(temporal_env) -> None:
    FakeHandlers.reset()
    FakeHandlers.constraint_entries = [
        ConstraintCheckEntry(mentor_index=0, violated=False, reason="ok"),
        ConstraintCheckEntry(mentor_index=1, violated=True, reason="wrong department"),
    ]
    params = MatchInput(
        mentee=_mentee(),
        mentors=[_mentor(0), _mentor(1)],
    )
    result = await _run_match(temporal_env, params)
    assert [entry["mentor_index"] for entry in result["filtered_out"]] == [1]
    assert "constraint" in result["filtered_out"][0]["reason"]
    assert all(match["mentor_index"] == 0 for match in result["matches"])


async def test_match_skips_constraint_check_when_disabled(temporal_env) -> None:
    FakeHandlers.reset()
    FakeHandlers.ensure_not_called("check_constraints")
    FakeHandlers.scores = [MatchEntry(mentor_index=0, score=50.0, rationale="fit")]
    params = MatchInput(mentee=_mentee(), mentors=[_mentor(0)], apply_constraints=False)
    result = await _run_match(temporal_env, params)
    assert result["matches"][0]["mentor_index"] == 0
    assert result["filtered_out"] == []


async def test_match_returns_no_matches_when_everyone_is_filtered(temporal_env) -> None:
    FakeHandlers.reset()
    FakeHandlers.ensure_not_called(
        "check_constraints", "embed_texts", "score_candidates"
    )
    params = MatchInput(
        mentee=_mentee(language=["en"]),
        mentors=[_mentor(0, language=["de"]), _mentor(1, language=["fr"])],
    )
    result = await _run_match(temporal_env, params)
    assert result["matches"] == []
    assert [entry["mentor_index"] for entry in result["filtered_out"]] == [0, 1]


async def test_match_shortlists_by_similarity_and_ranks_by_score(temporal_env) -> None:
    FakeHandlers.reset()
    FakeHandlers.vectors = [
        [1.0, 0.0],
        [0.9, 0.1],
        [0.0, 1.0],
        [0.5, 0.5],
        [0.8, 0.2],
    ]
    FakeHandlers.scores = [
        MatchEntry(mentor_index=1, score=90.0, rationale="best"),
        MatchEntry(mentor_index=0, score=70.0, rationale="good"),
    ]
    params = MatchInput(
        mentee=_mentee(),
        mentors=[_mentor(0), _mentor(1), _mentor(2), _mentor(3)],
        shortlist_size=2,
        apply_constraints=False,
    )
    result = await _run_match(temporal_env, params)
    assert [entry["mentor_index"] for entry in result["matches"]] == [3, 0]
    assert [entry["mentor_index"] for entry in result["filtered_out"]] == [2, 1]


async def test_embed_texts_batches_embedding_requests(monkeypatch) -> None:
    calls: list[int] = []

    async def fake_embeddings(params):  # noqa: ANN001
        calls.append(len(params.inputs))
        return SimpleNamespace(
            data=[SimpleNamespace(embedding=[1.0, 0.0]) for _ in params.inputs]
        )

    monkeypatch.setattr(mentor_matching, "mistralai_embeddings", fake_embeddings)
    result = await embed_texts(EmbedParams(texts=[f"text {i}" for i in range(100)]))
    assert calls == [64, 36]
    assert len(result) == 100


def test_languages_compatible() -> None:
    assert _languages_compatible(["en"], ["de", "en"])
    assert not _languages_compatible(["en"], ["de"])
    assert _languages_compatible([], ["de"])
    assert _languages_compatible(["EN"], [" en "])


def test_cosine() -> None:
    assert _cosine([1.0, 0.0], [1.0, 0.0]) == 1.0
    assert _cosine([1.0, 0.0], [0.0, 1.0]) == 0.0
    assert _cosine([0.0, 0.0], [1.0, 0.0]) == 0.0
    assert abs(_cosine([1.0, 1.0], [1.0, 0.0]) - 0.7071) < 0.001


def test_profile_text_uses_role_fields() -> None:
    mentee = _profile_text(_mentee(goals=["a"], skills_wanted=["b"], language=["en"]))
    mentor = _profile_text(
        _mentor(0, offers=["c"], skills_offered=["d"], language=["en"])
    )
    assert "a" in mentee and "b" in mentee
    assert "c" in mentor and "d" in mentor
    assert "a" not in mentor and "c" not in mentee
