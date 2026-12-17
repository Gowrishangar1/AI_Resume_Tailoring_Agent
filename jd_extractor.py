"""
jd_extractor.py
Extract skills, experience and keywords from a job description (JD) using an LLM API.

Setup:
    pip install pydantic
    pip install anthropic        # for Claude
    pip install google-genai     # for Gemini (has a free tier)
    pip install openai           # for OpenAI

API keys (set the one you use as an environment variable):
    ANTHROPIC_API_KEY, GEMINI_API_KEY, OPENAI_API_KEY

Usage:
    python jd_extractor.py jd.txt
    python jd_extractor.py jd.txt --provider gemini --out result.json
    cat jd.txt | python jd_extractor.py --provider openai
"""

import argparse
import json
import os
import sys
from typing import List, Optional

from pydantic import BaseModel, Field, ValidationError

# Default model per provider. Override with --model or the LLM_MODEL env variable.
DEFAULT_MODELS = {
    "anthropic": "claude-sonnet-5-5",
    "gemini": "gemini-2.5-flash",
    "openai": "gpt-4o-mini",
}


# ---------- 1. Output schema ----------
class ExperienceRequirement(BaseModel):
    min_years: Optional[float] = None
    max_years: Optional[float] = None
    description: Optional[str] = Field(None, description="Experience text as written in the JD")


class JDExtraction(BaseModel):
    job_title: Optional[str] = None
    company: Optional[str] = None
    location: Optional[str] = None
    work_mode: Optional[str] = Field(None, description="On-site, hybrid or remote, if stated")
    experience: ExperienceRequirement = Field(default_factory=ExperienceRequirement)
    education: List[str] = Field(default_factory=list)
    required_skills: List[str] = Field(default_factory=list)
    preferred_skills: List[str] = Field(default_factory=list)
    tools_technologies: List[str] = Field(default_factory=list)
    responsibilities: List[str] = Field(default_factory=list)
    action_verbs: List[str] = Field(default_factory=list)
    soft_skills: List[str] = Field(default_factory=list)
    domain_keywords: List[str] = Field(default_factory=list)
    ats_keywords: List[str] = Field(
        default_factory=list,
        description="Exact phrases from the JD a resume should contain, most important first",
    )


# ---------- 2. Prompt ----------
SYSTEM_PROMPT = """You are an expert technical recruiter and ATS analyst.
Extract structured information from the job description you are given.

Rules:
- Use ONLY what is stated in the JD. Never infer or invent skills, tools or years.
- Keep skill and keyword phrases exactly as worded in the JD (important for ATS matching).
- If a field is not mentioned, use null (or an empty list).
- required_skills are clearly mandatory; preferred_skills are 'nice to have' / 'good to have'.
- Respond with ONE valid JSON object only. No explanation, no markdown fences."""


def build_user_prompt(jd_text: str, error: Optional[str] = None) -> str:
    schema = json.dumps(JDExtraction.model_json_schema(), indent=2)
    prompt = f"Return JSON that matches this schema:\n{schema}\n\nJOB DESCRIPTION:\n\"\"\"\n{jd_text}\n\"\"\""
    if error:
        prompt += f"\n\nYour previous answer was invalid ({error}). Return corrected JSON only."
    return prompt


# ---------- 3. LLM providers ----------
def call_anthropic(system: str, user: str, model: str) -> str:
    import anthropic

    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
    resp = client.messages.create(
        model=model,
        max_tokens=2000,
        temperature=0,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    return "".join(block.text for block in resp.content if block.type == "text")


def call_gemini(system: str, user: str, model: str) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY") or os.getenv("GOOGLE_API_KEY"))
    resp = client.models.generate_content(
        model="gemini-3.8-flash",
        contents=user,
        config=types.GenerateContentConfig(
            system_instruction=system,
            temperature=0,
            response_mime_type="application/json",
        ),
    )
    return resp.text


def call_openai(system: str, user: str, model: str) -> str:
    from openai import OpenAI

    client = OpenAI()  # reads OPENAI_API_KEY
    resp = client.chat.completions.create(
        model=model,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    return resp.choices[0].message.content


PROVIDERS = {"anthropic": call_anthropic, "gemini": call_gemini, "openai": call_openai}


def call_llm(system: str, user: str, provider: str, model: str) -> str:
    return PROVIDERS[provider](system, user, model)


# ---------- 4. Parsing and extraction ----------
def parse_json(text: str) -> dict:
    """Pull the JSON object out of the model reply, even if it added fences or extra text."""
    text = text.strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object found in reply")
    return json.loads(text[start : end + 1])


def extract_jd(jd_text: str, provider: str = "anthropic", model: Optional[str] = None,
               retries: int = 2) -> JDExtraction:
    model = model or os.getenv("LLM_MODEL") or DEFAULT_MODELS[provider]
    error = None
    for attempt in range(retries + 1):
        raw = call_llm(SYSTEM_PROMPT, build_user_prompt(jd_text, error), provider, model)
        try:
            return JDExtraction.model_validate(parse_json(raw))
        except (ValueError, ValidationError) as exc:  # JSONDecodeError is a ValueError
            error = str(exc)[:300]
            print(f"Attempt {attempt + 1} failed: {error}", file=sys.stderr)
    raise RuntimeError("Could not get valid JSON from the model after retries.")


# ---------- 5. Command line ----------
def main() -> None:
    parser = argparse.ArgumentParser(description="Extract skills and experience from a JD.")
    parser.add_argument("jd_file", nargs="?", help="Path to a .txt file with the JD (or pipe via stdin)")
    parser.add_argument("--provider", choices=PROVIDERS.keys(),
                        default=os.getenv("LLM_PROVIDER", "anthropic"))
    parser.add_argument("--model", default=None, help="Override the default model")
    parser.add_argument("--out", default="jd_result.json", help="Output JSON file")
    args = parser.parse_args()

    if args.jd_file:
        with open(args.jd_file, encoding="utf-8") as f:
            jd_text = f.read()
    else:
        jd_text = sys.stdin.read()

    if not jd_text.strip():
        sys.exit("The JD text is empty.")

    result = extract_jd(jd_text, provider=args.provider, model=args.model)
    output = result.model_dump()

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(json.dumps(output, indent=2, ensure_ascii=False))
    print(f"\nSaved to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
