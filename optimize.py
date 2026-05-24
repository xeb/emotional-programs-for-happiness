# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "google-genai>=1.0.0",
#     "pydantic>=2.0",
# ]
# ///

"""
Optimization loop for SKILL.md.
Runs eval, collects failures, asks Gemini to rewrite SKILL.md to fix them,
then re-runs eval. Repeats for N iterations.
"""

import json
import sys
import time
from pathlib import Path

from google import genai
from google.genai import types

# Import from eval.py
sys.path.insert(0, str(Path(__file__).parent))
from eval import run_eval, load_skill, SessionEvaluation, get_all_personas

client = genai.Client()
MODEL = "gemini-3.5-flash"

SKILL_PATH = Path(__file__).parent / "SKILL.md"
RESULTS_DIR = Path(__file__).parent / "optimization_runs"


def collect_failures(results: list[SessionEvaluation]) -> str:
    lines = []
    for r in results:
        if r.failures:
            lines.append(f"\n## {r.persona_name} ({r.percentage:.0f}%)")
            for f in r.failures:
                lines.append(f"  - FAILURE: {f}")
            for s in r.suggestions:
                lines.append(f"  - SUGGESTION: {s}")
    return "\n".join(lines)


def optimize_skill(current_skill: str, failure_report: str, iteration: int) -> str:
    prompt = f"""You are an expert prompt engineer optimizing a SKILL.md file for a contemplative assessment skill based on Thomas Keating's framework.

The skill runs as a multi-turn conversation. A structured evaluator checks each session against a rubric. Below are the failures and suggestions from the latest evaluation run.

Your job: rewrite the SKILL.md to fix these failures while preserving everything that already works.

RULES:
1. Keep the YAML frontmatter exactly as-is (the --- delimited block at the top)
2. Do NOT remove any correct content -- only add, clarify, or strengthen
3. Focus changes on the specific failures reported
4. Common failure patterns and how to fix them:
   - "Centering Prayer not recommended" → Make the Phase 4 instructions more emphatic; add a bold reminder
   - "Frustration reactions not using Keating's terms" → List the exact terms more prominently; add instruction to always name them
   - "Temperament not identified" → Make the temperament question mandatory, not optional
   - "Expression channel missed" → Make expression channel assessment mandatory
   - "Spiritual bypass not flagged" → Add stronger detection criteria
   - "Identity statement missing" → Add instruction to always state it explicitly
5. If the same failure appears across multiple personas, it's a systemic issue -- fix it structurally
6. Keep the total length reasonable -- don't bloat the file with repetition
7. Every Phase 3 profile MUST include ALL labeled sections
8. Phase 4 MUST appear in the SAME response as Phase 3

ITERATION: {iteration}

FAILURE REPORT:
{failure_report}

CURRENT SKILL.MD:
{current_skill}

Output the complete, improved SKILL.md content. Start with the --- frontmatter and include everything through the Attribution section."""

    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    max_output_tokens=16384,
                    http_options={"timeout": 300_000},
                ),
            )
            return response.text
        except Exception as e:
            print(f"  Optimization API error (attempt {attempt+1}/3): {e}", flush=True)
            time.sleep(10 * (attempt + 1))
    raise RuntimeError("Failed to optimize SKILL.md after 3 attempts")


def run_optimization(num_iterations: int = 10, personas: list[str] | None = None):
    RESULTS_DIR.mkdir(exist_ok=True)

    if personas is None:
        personas = get_all_personas()

    current_skill = load_skill()
    best_score = 0.0
    best_skill = current_skill

    for iteration in range(1, num_iterations + 1):
        print(f"\n{'#'*70}", flush=True)
        print(f"  OPTIMIZATION ITERATION {iteration}/{num_iterations}", flush=True)
        print(f"{'#'*70}\n", flush=True)

        # Run eval
        results = run_eval(personas, verbose=False)

        total_pts = sum(r.total_points for r in results)
        total_max = sum(r.max_points for r in results)
        pct = 100 * total_pts / total_max if total_max > 0 else 0

        print(f"\n  Iteration {iteration} score: {total_pts}/{total_max} ({pct:.0f}%)", flush=True)
        for r in results:
            status = "PERFECT" if r.percentage == 100 else f"{r.percentage:.0f}%"
            print(f"    {r.persona_name:12s}  {r.total_points:2d}/{r.max_points:2d}  {status}", flush=True)
            for f in r.failures:
                print(f"      [-] {f}", flush=True)

        # Save iteration results
        iter_data = {
            "iteration": iteration,
            "total_points": total_pts,
            "max_points": total_max,
            "percentage": pct,
            "per_persona": [r.model_dump() for r in results],
        }
        (RESULTS_DIR / f"iter_{iteration:02d}.json").write_text(
            json.dumps(iter_data, indent=2)
        )
        (RESULTS_DIR / f"iter_{iteration:02d}_skill.md").write_text(current_skill)

        # Track best
        if pct > best_score:
            best_score = pct
            best_skill = current_skill
            print(f"\n  NEW BEST: {pct:.0f}%", flush=True)

        # Check for perfect score
        if pct >= 100:
            print(f"\n  PERFECT SCORE achieved at iteration {iteration}!", flush=True)
            break

        # Collect failures and optimize
        failure_report = collect_failures(results)
        if not failure_report.strip():
            print(f"\n  No failures to fix -- stopping.", flush=True)
            break

        print(f"\n  Optimizing SKILL.md based on {len([r for r in results if r.failures])} persona failures...", flush=True)
        new_skill = optimize_skill(current_skill, failure_report, iteration)

        # Validate the new skill has frontmatter
        if not new_skill.strip().startswith("---"):
            print("  WARNING: Optimizer output missing frontmatter, keeping current version", flush=True)
            continue

        # Write the new SKILL.md
        current_skill = new_skill
        SKILL_PATH.write_text(current_skill)
        print(f"  SKILL.md updated ({len(current_skill)} chars)", flush=True)

        # Brief pause between iterations to avoid rate limits
        time.sleep(2)

    # Ensure best version is saved
    if best_score > 0:
        SKILL_PATH.write_text(best_skill)
        print(f"\n{'#'*70}", flush=True)
        print(f"  OPTIMIZATION COMPLETE", flush=True)
        print(f"  Best score: {best_score:.0f}%", flush=True)
        print(f"  Best SKILL.md restored ({len(best_skill)} chars)", flush=True)
        print(f"  All iterations saved in {RESULTS_DIR}/", flush=True)
        print(f"{'#'*70}", flush=True)

    # Print summary of all iterations
    print(f"\n  Score progression:", flush=True)
    for i in range(1, iteration + 1):
        path = RESULTS_DIR / f"iter_{i:02d}.json"
        if path.exists():
            data = json.loads(path.read_text())
            print(f"    Iter {i:2d}: {data['percentage']:.0f}%", flush=True)


def main():
    num_iterations = 10
    personas = None

    args = sys.argv[1:]
    if args and args[0].isdigit():
        num_iterations = int(args.pop(0))
    if args:
        personas = args

    run_optimization(num_iterations, personas)


if __name__ == "__main__":
    main()
