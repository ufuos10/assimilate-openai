"""Library with OpenAI API solutions as functions

References:

OpenAI Python SDK (v1+): https://github.com/openai/openai-python
"""

import os

from openai import OpenAI

# Model name is configurable so it can be changed without editing the code,
# for example: export OPENAI_MODEL="gpt-4o-mini"
MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")


def _get_client():
    """Create the API client (reads OPENAI_API_KEY from the environment).

    Created on demand so that importing this module works even when the key
    is not set, for example during tests.
    """
    return OpenAI()
    

def _strip_code_fences(text):
    """Remove a surrounding ``` markdown fence if the model added one."""
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        lines = lines[1:]  # drop the opening fence (and its language tag)
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines)
    return text.strip()


def submit_question(text):
    """This submits a question to the OpenAI API"""
    response = _get_client().chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "Answer the question briefly and factually."},
            {"role": "user", "content": text},
        ],
        temperature=0,
        max_tokens=300,
    )
    return response.choices[0].message.content.strip()


# build a function that converts a comment into code in any language
def create_code(text, language):
    """This submits a comment to the OpenAI API to create code in any language

    Example:
        language = 'Python3'
        text = "Calculate the mean distance between an array of points"
        create_code(text, language)

    """
    response = _get_client().chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    f"You write {language} code. Reply with only the code, "
                    "no explanation and no markdown formatting."
                ),
            },
            {"role": "user", "content": text},
        ],
        temperature=0,
        max_tokens=300,
    )
    return _strip_code_fences(response.choices[0].message.content)