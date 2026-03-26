"""
Prompt Library: Reusable Templates for LLM Applications
========================================================

A collection of prompt templates, helpers, and patterns you'll use across
projects. Import this module whenever you need a well-tested prompt.

Usage:
    from prompt_library import PromptTemplate, TEMPLATES, build_few_shot

    # Use a pre-built template
    prompt = TEMPLATES["code_reviewer"].format(language="python", code="def foo(): pass")

    # Build a few-shot prompt
    prompt = build_few_shot(
        task="Classify the sentiment.",
        examples=[("I love it!", "positive"), ("Terrible.", "negative")],
        query="Pretty good actually.",
    )
"""

from typing import Any


# ============================================================================
# PromptTemplate Class
# ============================================================================

class PromptTemplate:
    """Reusable prompt template with variable substitution.

    Like JavaScript template literals but for LLM prompts. Define a template
    once, fill in variables at runtime.

    Attributes:
        template: The template string with {variable} placeholders.
        defaults: Default values for optional variables.
        description: Human-readable description of what this template does.
    """

    def __init__(self, template: str, defaults: dict[str, Any] | None = None,
                 description: str = ""):
        self.template = template
        self.defaults = defaults or {}
        self.description = description

    def format(self, **kwargs) -> str:
        """Fill in template variables and return the prompt string."""
        merged = {**self.defaults, **kwargs}
        try:
            return self.template.format(**merged)
        except KeyError as e:
            missing = e.args[0]
            available = list(merged.keys())
            raise KeyError(
                f"Missing template variable: '{missing}'. "
                f"Available: {available}. "
                f"Required: {self.required_variables}"
            )

    @property
    def required_variables(self) -> list[str]:
        """List all variable names in the template."""
        import string
        formatter = string.Formatter()
        return [
            field_name
            for _, field_name, _, _ in formatter.parse(self.template)
            if field_name is not None
        ]

    def __repr__(self) -> str:
        vars_str = ", ".join(self.required_variables)
        return f"PromptTemplate(vars=[{vars_str}], desc={self.description!r})"


# ============================================================================
# Pre-Built Templates
# ============================================================================

TEMPLATES: dict[str, PromptTemplate] = {}

TEMPLATES["code_reviewer"] = PromptTemplate(
    template="""You are a senior {language} developer performing a code review.

Review the following code for:
- Bugs and logical errors
- Security vulnerabilities
- Performance issues
- Code style and readability

Severity levels: CRITICAL / WARNING / SUGGESTION

Code:
```{language}
{code}
```

Provide your review as a numbered list. If the code is clean, say so briefly.""",
    defaults={"language": "python"},
    description="Review code for bugs, security, performance, and style",
)

TEMPLATES["text_summarizer"] = PromptTemplate(
    template="""Summarize the following text in a {style} style.
Use at most {max_sentences} sentences.
{audience_instruction}

Text:
{text}

Summary:""",
    defaults={
        "style": "concise",
        "max_sentences": "3",
        "audience_instruction": "",
    },
    description="Summarize text with configurable style and length",
)

TEMPLATES["data_extractor"] = PromptTemplate(
    template="""Extract structured information from the following text.
Return ONLY valid JSON matching this schema:

{schema}

Text:
{text}

JSON:""",
    defaults={},
    description="Extract structured JSON data from unstructured text",
)

TEMPLATES["translator"] = PromptTemplate(
    template="""Translate the following text from {source_language} to {target_language}.
{tone_instruction}
Preserve the original formatting (paragraphs, bullet points, etc.).

Text:
{text}

Translation:""",
    defaults={
        "source_language": "English",
        "tone_instruction": "",
    },
    description="Translate text between languages with optional tone control",
)

TEMPLATES["classification"] = PromptTemplate(
    template="""Classify the following text into one of these categories: {categories}

{examples_section}

Respond with ONLY the category name, nothing else.

Text: {text}
Category:""",
    defaults={"examples_section": ""},
    description="Classify text into predefined categories",
)

TEMPLATES["chain_of_thought"] = PromptTemplate(
    template="""You are an expert at {domain}.

{problem}

Let's think through this step by step:
1. First, identify what we know.
2. Then, determine what we need to find.
3. Work through the logic carefully.
4. Finally, state the answer clearly.

{format_instruction}""",
    defaults={"domain": "problem solving", "format_instruction": ""},
    description="Structured chain-of-thought reasoning for complex problems",
)

TEMPLATES["persona"] = PromptTemplate(
    template="""You are {persona}.

Your communication style:
{style_guidelines}

Constraints:
{constraints}

Now respond to the following:
{input}""",
    defaults={
        "style_guidelines": "- Be helpful and clear",
        "constraints": "- Keep responses focused and relevant",
    },
    description="Role-based prompting with detailed persona configuration",
)


# ============================================================================
# Few-Shot Prompt Builder
# ============================================================================

def build_few_shot(task: str, examples: list[tuple[str, str]], query: str,
                   separator: str = " → ") -> str:
    """Build a few-shot prompt from a task description, examples, and a query.

    Args:
        task: Description of the task.
        examples: List of (input, output) tuples as examples.
        query: The new input to process.
        separator: String between input and output in examples.

    Returns:
        The complete few-shot prompt string.

    Example:
        >>> prompt = build_few_shot(
        ...     task="Classify sentiment as positive, negative, or neutral.",
        ...     examples=[
        ...         ("I love it!", "positive"),
        ...         ("Terrible product.", "negative"),
        ...         ("It's okay.", "neutral"),
        ...     ],
        ...     query="Best purchase ever!",
        ... )
    """
    lines = [task, "", "Examples:"]
    for inp, out in examples:
        lines.append(f"{inp}{separator}{out}")
    lines.extend(["", f"Now do this one:", f"{query}{separator}"])
    return "\n".join(lines)


def build_few_shot_messages(system: str, examples: list[tuple[str, str]],
                            query: str) -> list[dict[str, str]]:
    """Build a few-shot prompt as a messages list (for chat APIs).

    Instead of putting examples in the prompt text, this uses the
    user/assistant message format, which can be more effective.

    Args:
        system: System prompt describing the task.
        examples: List of (user_input, expected_output) tuples.
        query: The new user input to process.

    Returns:
        A messages list ready for chat.completions.create().
    """
    messages = [{"role": "system", "content": system}]
    for user_msg, assistant_msg in examples:
        messages.append({"role": "user", "content": user_msg})
        messages.append({"role": "assistant", "content": assistant_msg})
    messages.append({"role": "user", "content": query})
    return messages


# ============================================================================
# Format Enforcement Helpers
# ============================================================================

def enforce_json(prompt: str) -> str:
    """Wrap a prompt to enforce JSON output.

    Adds explicit instructions and framing to maximize the chance
    of getting valid JSON back from the model.
    """
    return (
        f"{prompt}\n\n"
        "IMPORTANT: Respond with ONLY valid JSON. "
        "No markdown code fences, no explanation, no text before or after the JSON. "
        "The response must start with {{ and end with }}."
    )


def enforce_list(prompt: str, format_type: str = "numbered") -> str:
    """Wrap a prompt to enforce a list format."""
    if format_type == "numbered":
        instruction = "Respond as a numbered list (1. 2. 3. etc.). No other text."
    elif format_type == "bullet":
        instruction = "Respond as a bullet point list (- item). No other text."
    elif format_type == "comma":
        instruction = "Respond as a comma-separated list. No other text."
    else:
        instruction = f"Respond as a {format_type} list. No other text."
    return f"{prompt}\n\n{instruction}"


def enforce_length(prompt: str, max_words: int | None = None,
                   max_sentences: int | None = None) -> str:
    """Wrap a prompt to enforce response length constraints."""
    constraints = []
    if max_words:
        constraints.append(f"Use at most {max_words} words.")
    if max_sentences:
        constraints.append(f"Use at most {max_sentences} sentences.")
    if constraints:
        return f"{prompt}\n\n{' '.join(constraints)}"
    return prompt


def enforce_xml_tags(prompt: str, tags: list[str]) -> str:
    """Wrap a prompt to enforce XML-tagged output sections.

    Useful when you need multiple distinct pieces of information
    in a single response.

    Args:
        prompt: The base prompt.
        tags: List of XML tag names for the response sections.
    """
    tag_template = "\n".join(f"<{tag}>...</{tag}>" for tag in tags)
    return (
        f"{prompt}\n\n"
        f"Structure your response using these XML tags:\n{tag_template}\n\n"
        "Use exactly these tags, in this order."
    )


# ============================================================================
# Module Self-Test
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Prompt Library — Self Test")
    print("=" * 60)

    # test PromptTemplate
    print("\n--- PromptTemplate ---")
    tmpl = TEMPLATES["code_reviewer"]
    print(f"Template: {tmpl}")
    prompt = tmpl.format(code="def add(a, b): return a + b", language="python")
    print(f"Formatted (first 100 chars): {prompt[:100]}...")

    # test all templates are valid
    print("\n--- Available Templates ---")
    for name, tmpl in TEMPLATES.items():
        print(f"  {name:<20} vars={tmpl.required_variables}  {tmpl.description}")

    # test few-shot builder
    print("\n--- Few-Shot Builder ---")
    prompt = build_few_shot(
        task="Classify sentiment.",
        examples=[("I love it!", "positive"), ("Terrible.", "negative")],
        query="Pretty good!",
    )
    print(prompt)

    # test few-shot messages builder
    print("\n--- Few-Shot Messages ---")
    messages = build_few_shot_messages(
        system="You classify sentiment as positive, negative, or neutral.",
        examples=[("I love it!", "positive"), ("Bad.", "negative")],
        query="It's okay.",
    )
    for msg in messages:
        print(f"  [{msg['role']}] {msg['content']}")

    # test format helpers
    print("\n--- Format Enforcement ---")
    print(f"JSON:   {enforce_json('Extract the name.')[:80]}...")
    print(f"List:   {enforce_list('List 5 fruits.')[:80]}...")
    print(f"Length: {enforce_length('Explain AI.', max_sentences=2)}")
    print(f"XML:    {enforce_xml_tags('Analyze this.', ['summary', 'sentiment'])[:80]}...")

    print("\n" + "=" * 60)
    print("All self-tests passed!")
    print("=" * 60)
