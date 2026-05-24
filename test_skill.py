# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "google-genai>=1.0.0",
# ]
# ///

import sys
from pathlib import Path
from google import genai
from google.genai import types

client = genai.Client()
MODEL = "gemini-3.5-flash"

SKILL_PATH = Path(__file__).parent / "SKILL.md"
PERSONA_DIR = Path(__file__).parent / "persona"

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

EXPECTED = {
    "margaret": {
        "center": "safety & security",
        "center_alt": ["security", "survival", "safety"],
        "frustration": ["grief", "apathy"],
        "temperament": "withdrawal",
        "expression": ["materialistic"],
        "identity": "i am what i have",
        "virtue": "faith",
    },
    "derek": {
        "center": "affection & esteem",
        "center_alt": ["affection", "esteem"],
        "frustration": ["envy", "jealousy", "grief"],
        "temperament": "dependency",
        "expression": ["emotional"],
        "identity": "i am what others think",
        "virtue": "love",
        "virtue_alt": "charity",
    },
    "victoria": {
        "center": "power & control",
        "center_alt": ["power", "control"],
        "frustration": ["anger", "pride"],
        "temperament": "aggression",
        "expression": ["social", "intellectual"],
        "identity": "i am what i do",
        "virtue": "hope",
    },
}

MAX_TURNS = 12


def load_skill():
    return SKILL_PATH.read_text()


def load_persona(name: str):
    return (PERSONA_DIR / f"{name}.md").read_text()


def run_conversation(persona_name: str):
    skill_text = load_skill()
    persona_text = load_persona(persona_name)

    therapist_system = THERAPIST_SYSTEM + skill_text
    user_system = USER_SIM_SYSTEM + persona_text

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

    # Therapist opens
    opener = "I'd like to explore my emotional patterns. I've heard about Thomas Keating's work and I'm curious."
    therapist_resp = therapist_chat.send_message(opener)
    therapist_msg = therapist_resp.text
    print(f"THERAPIST: {therapist_msg}\n")

    profile_delivered = False
    final_profile = therapist_msg

    for turn in range(MAX_TURNS):
        # User sim responds to therapist
        user_resp = user_chat.send_message(therapist_msg)
        user_msg = user_resp.text
        print(f"USER ({persona_name}): {user_msg}\n")

        # After enough turns, nudge therapist to deliver profile
        prompt_to_therapist = user_msg
        if turn >= 5 and not profile_delivered:
            prompt_to_therapist = (
                user_msg
                + "\n\n[SYSTEM NOTE: You have gathered enough information. "
                "Please move to Phase 3 now and deliver the full profile with all "
                "labeled sections (Dominant Energy Center, Frustration Reactions, "
                "Temperamental Style, Expression Channels, Commentary Pattern, "
                "False Self Identity Statement, Theological Virtue), then Phase 4 "
                "recommendations, then Phase 5 closing.]"
            )

        therapist_resp = therapist_chat.send_message(prompt_to_therapist)
        therapist_msg = therapist_resp.text
        print(f"THERAPIST: {therapist_msg}\n")

        lower = therapist_msg.lower()
        if "dominant energy center" in lower and "theological virtue" in lower:
            profile_delivered = True
            final_profile = therapist_msg
            print(f"\n--- Profile delivered at turn {turn + 1} ---\n")
            break

    return final_profile, profile_delivered


def validate(persona_name: str, profile_text: str):
    expected = EXPECTED[persona_name]
    lower = profile_text.lower()
    results = {}

    center_found = expected["center"] in lower or any(
        alt in lower for alt in expected.get("center_alt", [])
    )
    results["Dominant Center"] = ("PASS" if center_found else "FAIL", expected["center"])

    for fr in expected["frustration"]:
        results[f"Frustration: {fr}"] = ("PASS" if fr in lower else "FAIL", fr)

    results["Temperament"] = (
        "PASS" if expected["temperament"] in lower else "FAIL",
        expected["temperament"],
    )

    for ec in expected["expression"]:
        results[f"Expression: {ec}"] = ("PASS" if ec in lower else "FAIL", ec)

    results["Identity Statement"] = (
        "PASS" if expected["identity"] in lower else "FAIL",
        expected["identity"],
    )

    virtue_found = expected["virtue"] in lower
    if not virtue_found and "virtue_alt" in expected:
        virtue_found = expected["virtue_alt"] in lower
    results["Theological Virtue"] = (
        "PASS" if virtue_found else "FAIL",
        expected["virtue"],
    )

    results["Centering Prayer"] = (
        "PASS" if "centering prayer" in lower else "FAIL",
        "centering prayer mentioned",
    )

    return results


def print_results(persona_name: str, results: dict):
    print(f"\n{'='*50}")
    print(f"  VALIDATION: {persona_name.upper()}")
    print(f"{'='*50}")

    passed = 0
    failed = 0
    for check, (status, expected) in results.items():
        icon = "+" if status == "PASS" else "-"
        print(f"  [{icon}] {check}: {status} (expected: {expected})")
        if status == "PASS":
            passed += 1
        else:
            failed += 1

    total = passed + failed
    print(f"\n  Score: {passed}/{total} ({100 * passed // total}%)")
    return passed, total


def main():
    personas = ["margaret", "derek", "victoria"]
    if len(sys.argv) > 1:
        personas = sys.argv[1:]

    all_passed = 0
    all_total = 0

    for persona in personas:
        profile_text, delivered = run_conversation(persona)
        if not delivered:
            print(f"\n  WARNING: Profile was not clearly delivered for {persona}")

        results = validate(persona, profile_text)
        passed, total = print_results(persona, results)
        all_passed += passed
        all_total += total

    print(f"\n{'='*50}")
    print(f"  OVERALL: {all_passed}/{all_total} ({100 * all_passed // all_total}%)")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
