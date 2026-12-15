"""Local test client for the mentor matching workflows.

Run the worker first (see LOCAL_TESTING.md at the repository root), then from
`apps/worker/`:

    uv run --all-packages python scripts/local_test.py structure --role mentee --text "..."
    uv run --all-packages python scripts/local_test.py structure --role mentor --text "..."
    uv run --all-packages python scripts/local_test.py match --input match_input.json
    uv run --all-packages python scripts/local_test.py demo

`structure` and `match` execute one workflow and print the result JSON. `demo`
runs the full loop end to end: it structures one mentee text and two mentor
texts, then matches the mentee against the structured mentors.
"""

import argparse
import asyncio
import json
import sys

from mistralai_capabilities.workflows.client import get_client

from worker.workflows.mentor_matching import (
    DEFAULT_EXCLUSION_LIST,
    MatchInput,
    MenteeProfile,
    MentorProfile,
    StructureInput,
)

DEMO_MENTEE_TEXT = (
    "I have been a software engineer for six years and I want to move into product "
    "management, ideally in a different department. I need to get better at stakeholder "
    "management and public speaking. I would love a mentor who has switched careers "
    "themselves, preferably a woman, and I can communicate in German or English. "
    "For context, I manage a chronic illness, so I prefer remote sessions."
)

DEMO_MENTOR_TEXTS = [
    (
        "I am a senior product manager and switched from engineering five years ago. "
        "I coach people on stakeholder management, roadmaps and presenting to "
        "executives. I mentor in English and German, and I am happy to support "
        "anyone moving from engineering to product.",
    ),
    (
        "I am a staff software engineer focused on distributed systems and mentoring "
        "engineers on architecture and code review. Sessions in English only. "
        "Outside work I compete in triathlons.",
    ),
]


async def _execute(client, workflow_name: str, payload: dict) -> dict:
    response = await client.workflows.execute_workflow_async(
        workflow_identifier=workflow_name,
        input=payload,
        wait_for_result=True,
        timeout_seconds=300,
    )
    return json.loads(json.dumps(response.result, default=str))


async def run_structure(client, args: argparse.Namespace) -> None:
    exclusion_list = (
        args.exclude.split(",") if args.exclude else list(DEFAULT_EXCLUSION_LIST)
    )
    result = await _execute(
        client,
        "structure_profile",
        StructureInput(
            role=args.role,
            free_text=args.text,
            exclusion_list=exclusion_list,
        ).model_dump(mode="json"),
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


async def run_match(client, args: argparse.Namespace) -> None:
    with open(args.input, encoding="utf-8") as file:
        payload = json.load(file)
    result = await _execute(
        client, "match_mentors", MatchInput(**payload).model_dump(mode="json")
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


async def run_demo(client) -> None:
    print("Structuring 1 mentee and 2 mentors...\n")
    mentee = await _execute(
        client,
        "structure_profile",
        StructureInput(role="mentee", free_text=DEMO_MENTEE_TEXT).model_dump(
            mode="json"
        ),
    )
    print("Mentee profile:")
    print(json.dumps(mentee, indent=2, ensure_ascii=False))

    mentors = []
    for index, text in enumerate(DEMO_MENTOR_TEXTS):
        structured = await _execute(
            client,
            "structure_profile",
            StructureInput(role="mentor", free_text=text).model_dump(mode="json"),
        )
        print(f"\nMentor {index} profile:")
        print(json.dumps(structured, indent=2, ensure_ascii=False))
        mentors.append(structured["mentor_profile"])

    print("\nMatching...\n")
    result = await _execute(
        client,
        "match_mentors",
        MatchInput(
            mentee=MenteeProfile(**mentee["mentee_profile"]),
            mentors=[MentorProfile(**profile) for profile in mentors],
            top_k=2,
        ).model_dump(mode="json"),
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    structure = sub.add_parser("structure", help="Run structure_profile on one text")
    structure.add_argument("--role", choices=["mentee", "mentor"], required=True)
    structure.add_argument("--text", required=True)
    structure.add_argument(
        "--exclude",
        help="Comma-separated exclusion categories (default: the built-in list)",
    )

    match = sub.add_parser("match", help="Run match_mentors with a JSON input file")
    match.add_argument("--input", required=True, help="Path to a MatchInput JSON file")

    sub.add_parser("demo", help="Structure sample texts and match them end to end")

    args = parser.parse_args()
    client = await get_client()
    if args.command == "structure":
        await run_structure(client, args)
    elif args.command == "match":
        await run_match(client, args)
    else:
        await run_demo(client)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        sys.exit(130)
