"""
Parsing Error Template

This template defines the error message shown to the LLM when it produces
an output that cannot be parsed by the ReAct agent parser.
It covers BOTH:
- invalid JSON in Action Input
- missing/invalid ReAct format (Action/Action Input or Final Answer)
"""

PARSING_ERROR_TEMPLATE = """Parsing error: {error}

You MUST respond using EXACTLY ONE of the following two formats.

FORMAT A (call a tool):
Action: <tool_name>
Action Input: <valid JSON object>

JSON RULES:
- Use double quotes for keys and string values
- Use curly braces for Action Input: {{}}
- For no parameters: {{}}
- For one parameter: {{"drone_id": "drone-001"}}
- For multiple parameters: {{"drone_id": "drone-001", "altitude": 15.0}}
- Numbers WITHOUT quotes, strings WITH quotes

FORMAT B (finish the task):
Final Answer: <a clear concise answer> [TASK DONE]

CRITICAL:
- If the task is complete, you MUST use FORMAT B.
- Do NOT output [TASK DONE] anywhere except at the end of the Final Answer line.
- Do NOT include any extra text outside the chosen format.
"""
