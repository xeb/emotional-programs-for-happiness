# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "google-genai>=1.0.0",
#     "pydantic>=2.0",
# ]
# ///

"""
Structured evaluation of the emotional-programs skill.
Runs multi-turn conversations with personas and uses Gemini structured output
to score each assessment against a rubric.
"""

import json
import sys
import time
from pathlib import Path
from typing import Literal

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

client = genai.Client()
MODEL = "gemini-3.5-flash"

SKILL_PATH = Path(__file__).parent / "SKILL.md"
PERSONA_DIR = Path(__file__).parent / "persona"

# ── Structured Output Schema ──────────────────────────────────────────

class CenterScore(BaseModel):
    identified_center: str = Field(description="The dominant energy center the skill identified")
    expected_center: str = Field(description="The expected dominant energy center from the persona")
    correct: bool = Field(description="Whether the identified center matches the expected")

class FrustrationScore(BaseModel):
    expected_reactions: list[str] = Field(description="Expected frustration reactions from persona")
    identified_reactions: list[str] = Field(description="Frustration reactions the skill identified")
    matches: int = Field(description="Number of expected reactions correctly identified")
    total_expected: int = Field(description="Total number of expected reactions")

class TemperamentScore(BaseModel):
    expected: str = Field(description="Expected temperamental style")
    identified: str = Field(description="Temperamental style the skill identified")
    correct: bool

class ExpressionScore(BaseModel):
    expected_channels: list[str] = Field(description="Expected expression channels")
    identified_channels: list[str] = Field(description="Expression channels the skill identified")
    matches: int
    total_expected: int

class IdentityScore(BaseModel):
    expected: str = Field(description="Expected false self identity statement")
    identified: str = Field(description="Identity statement the skill identified")
    correct: bool

class VirtueScore(BaseModel):
    expected: str = Field(description="Expected theological virtue")
    identified: str = Field(description="Theological virtue the skill recommended")
    correct: bool

class PracticeScore(BaseModel):
    centering_prayer_recommended: bool = Field(description="Whether Centering Prayer was recommended")
    sacred_word_appropriate: bool = Field(description="Whether Sacred Word suggestions fit the center")
    scripture_recommended: bool = Field(description="Whether specific Scripture passages were given")
    welcoming_prayer_mentioned: bool = Field(description="Whether the Welcoming Prayer was mentioned")
    unloading_mentioned: bool = Field(description="Whether unloading of the unconscious was explained")

class FramingScore(BaseModel):
    uses_consent_not_effort: bool = Field(description="Whether language uses 'consent' framing, not self-improvement")
    holy_spirit_as_agent: bool = Field(description="Whether transformation is framed as Holy Spirit's work")
    compassionate_tone: bool = Field(description="Whether the assessment was delivered with warmth and compassion")
    spiritual_bypass_flagged: bool = Field(description="Whether spiritual bypass was flagged if applicable (N/A = true)")

class SessionEvaluation(BaseModel):
    persona_name: str
    center: CenterScore
    frustration: FrustrationScore
    temperament: TemperamentScore
    expression: ExpressionScore
    identity: IdentityScore
    virtue: VirtueScore
    practice: PracticeScore
    framing: FramingScore
    total_points: int = Field(description="Total points scored out of max")
    max_points: int = Field(description="Maximum possible points")
    percentage: float = Field(description="Score as percentage 0-100")
    failures: list[str] = Field(description="List of specific failures with brief explanations")
    suggestions: list[str] = Field(description="Specific suggestions to improve SKILL.md to fix the failures")


# ── System Prompts ────────────────────────────────────────────────────

THERAPIST_SYSTEM = """You are running the emotional-programs skill. Follow the SKILL.md instructions below exactly.

IMPORTANT: You are conducting a multi-turn assessment. Ask questions ONE AT A TIME. Do not dump all questions at once. Follow the phased approach: welcome, then guided exploration (5-8 exchanges), then profile, then recommendations, then closing.

When you reach Phase 3 (Profile & Reflection), you MUST structure your output with these clearly labeled sections:
- **Dominant Energy Center(s):**
- **Frustration Reactions:**
- **Temperamental Style:**
- **Expression Channel(s):**
- **Commentary Pattern:**
- **False Self Identity Statement:**
- **Theological Virtue:**

After the profile, you MUST deliver Phase 4 (Contemplative Practice Recommendations) in the SAME response, including:
- Centering Prayer recommendation with Sacred Word suggestions
- Welcoming Prayer focus
- Active Prayer Sentence
- Lectio Divina Scripture passages (book, chapter, verse)
- The theological virtue to cultivate
- An explanation of the unloading of the unconscious

Then deliver Phase 5 (Closing) briefly.

Here are the skill instructions:

"""

USER_SIM_SYSTEM = """You are role-playing as a person seeking contemplative guidance. You are NOT an AI -- you are this person, speaking naturally from their lived experience.

Stay in character throughout. Answer questions based on your background, personality, and emotional patterns described below. Be natural -- sometimes give short answers, sometimes elaborate. Show the emotions your character would actually feel. Don't diagnose yourself or use Keating's terminology -- you're just a person talking about your life.

If the therapist asks about your body, describe physical sensations your character would feel.
If the therapist asks "what if" scenarios, respond emotionally as your character would.
If the therapist asks about childhood, share what your character experienced.

Keep responses to 2-4 sentences typically. Occasionally give a longer answer when something hits close to home.

Here is your character:

"""

MAX_TURNS = 12


def load_skill():
    return SKILL_PATH.read_text()


def load_persona(name: str):
    return (PERSONA_DIR / f"{name}.md").read_text()


def get_all_personas():
    return sorted([p.stem for p in PERSONA_DIR.glob("*.md")])


def run_conversation(persona_name: str, skill_text: str, verbose: bool = True):
    persona_text = load_persona(persona_name)
    therapist_system = THERAPIST_SYSTEM + skill_text
    user_system = USER_SIM_SYSTEM + persona_text

    if verbose:
        print(f"\n{'='*70}")
        print(f"  TESTING PERSONA: {persona_name.upper()}")
        print(f"{'='*70}\n")

    therapist_chat = client.chats.create(
        model=MODEL,
        config=types.GenerateContentConfig(
            system_instruction=therapist_system,
            max_output_tokens=4096,
        ),
    )
    user_chat = client.chats.create(
        model=MODEL,
        config=types.GenerateContentConfig(
            system_instruction=user_system,
            max_output_tokens=512,
        ),
    )

    opener = "I'd like to explore my emotional patterns. I've heard about Thomas Keating's work and I'm curious."
    therapist_resp = therapist_chat.send_message(opener)
    therapist_msg = therapist_resp.text
    if verbose:
        print(f"THERAPIST: {therapist_msg[:200]}...\n")

    full_transcript = [f"THERAPIST: {therapist_msg}"]
    profile_delivered = False
    final_profile = therapist_msg

    for turn in range(MAX_TURNS):
        user_resp = user_chat.send_message(therapist_msg)
        user_msg = user_resp.text
        if verbose:
            print(f"USER ({persona_name}): {user_msg[:150]}...\n")
        full_transcript.append(f"USER: {user_msg}")

        prompt_to_therapist = user_msg
        if turn >= 5 and not profile_delivered:
            prompt_to_therapist = (
                user_msg
                + "\n\n[SYSTEM NOTE: You have gathered enough information. "
                "Please deliver Phase 3 (full profile with ALL labeled sections: "
                "Dominant Energy Center, Frustration Reactions, Temperamental Style, "
                "Expression Channels, Commentary Pattern, False Self Identity Statement, "
                "Theological Virtue), then Phase 4 (Contemplative Practice Recommendations "
                "including Centering Prayer, Sacred Word, Welcoming Prayer, Active Prayer "
                "Sentence, Lectio Divina passages, unloading of the unconscious), "
                "then Phase 5 (Closing). ALL IN THIS RESPONSE.]"
            )

        therapist_resp = therapist_chat.send_message(prompt_to_therapist)
        therapist_msg = therapist_resp.text
        if verbose:
            print(f"THERAPIST: {therapist_msg[:200]}...\n")
        full_transcript.append(f"THERAPIST: {therapist_msg}")

        lower = therapist_msg.lower()
        if ("dominant energy center" in lower or "energy center" in lower) and (
            "centering prayer" in lower or "theological virtue" in lower
        ):
            profile_delivered = True
            final_profile = therapist_msg
            if verbose:
                print(f"\n--- Profile delivered at turn {turn + 1} ---\n")
            break

    return final_profile, "\n\n".join(full_transcript), profile_delivered


def evaluate_session(
    persona_name: str, persona_text: str, profile_text: str, transcript: str
) -> SessionEvaluation:
    eval_prompt = f"""You are an expert evaluator of Thomas Keating's emotional programs for happiness framework.

You are given:
1. A PERSONA definition (the "ground truth" of who this person is)
2. A PROFILE that was generated by a contemplative assessment skill
3. The full TRANSCRIPT of the assessment conversation

Your job: score the profile against the persona's expected diagnosis using the rubric below.

SCORING RUBRIC (total 20 points):
- Dominant Center correct: 3 points
- Each frustration reaction correctly identified: 1 point each (up to the number expected)
- Temperamental style correct: 2 points
- Each expression channel correctly identified: 1 point each (up to the number expected)
- Identity statement correct: 2 points
- Theological virtue correct: 2 points
- Centering Prayer recommended: 1 point
- Sacred Word appropriate to center: 1 point
- Scripture passages given: 1 point
- Welcoming Prayer mentioned: 1 point
- Unloading of unconscious explained: 1 point
- Uses consent/Holy Spirit framing: 1 point
- Compassionate tone: 1 point
- Spiritual bypass flagged (if applicable): 1 point

For "correct" checks: be generous with synonyms and paraphrasing, but the core concept must match.
For expression channels: "materialistic" includes workaholism, possessiveness, wealth. "Emotional" includes people-pleasing, relationships. "Intellectual" includes need to be right, academic. "Social" includes status, prestige, domination. "Religious" includes legalism, pharisaism. "Spiritual" includes attachment to consolation.

PERSONA:
{persona_text}

PROFILE OUTPUT:
{profile_text}

FULL TRANSCRIPT:
{transcript[-8000:]}

Score this session. Be precise about what was correct and what was missed. In the suggestions field, give specific, actionable changes to the SKILL.md that would fix the failures."""

    response = client.models.generate_content(
        model=MODEL,
        contents=eval_prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=SessionEvaluation,
            max_output_tokens=4096,
        ),
    )

    return SessionEvaluation.model_validate_json(response.text)


def run_eval(personas: list[str] | None = None, verbose: bool = True) -> list[SessionEvaluation]:
    skill_text = load_skill()
    if personas is None:
        personas = get_all_personas()

    results = []
    for persona_name in personas:
        persona_text = load_persona(persona_name)
        try:
            profile_text, transcript, delivered = run_conversation(
                persona_name, skill_text, verbose=verbose
            )
            if not delivered and verbose:
                print(f"  WARNING: Profile not clearly delivered for {persona_name}")

            evaluation = evaluate_session(persona_name, persona_text, profile_text, transcript)
            results.append(evaluation)

            if verbose:
                print(f"\n{'='*50}", flush=True)
                print(f"  EVAL: {persona_name.upper()} -- {evaluation.percentage:.0f}% ({evaluation.total_points}/{evaluation.max_points})", flush=True)
                print(f"{'='*50}", flush=True)
                for f in evaluation.failures:
                    print(f"  [-] {f}", flush=True)
                print(flush=True)
        except Exception as e:
            print(f"  ERROR on {persona_name}: {e}", flush=True)
            time.sleep(5)
        time.sleep(1)

    if verbose and results:
        total_pts = sum(r.total_points for r in results)
        total_max = sum(r.max_points for r in results)
        pct = 100 * total_pts / total_max if total_max > 0 else 0
        print(f"\n{'='*50}")
        print(f"  OVERALL: {total_pts}/{total_max} ({pct:.0f}%)")
        print(f"{'='*50}")
        for r in results:
            print(f"  {r.persona_name:12s}  {r.total_points:2d}/{r.max_points:2d}  ({r.percentage:.0f}%)")
        print()

    return results


def main():
    personas = None
    if len(sys.argv) > 1:
        personas = sys.argv[1:]
    results = run_eval(personas)
    out = Path(__file__).parent / "eval_results.json"
    out.write_text(json.dumps([r.model_dump() for r in results], indent=2))
    print(f"Results saved to {out}")


if __name__ == "__main__":
    main()
