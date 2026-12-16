# %% [markdown]
# # LLM tool calling with Python functions
#
# Let a chat model request a calculation and use Python to compute the answer. The generate callback accepts a message history and returns text. Connect it to the generation template or test it with a fixed reply.

# %%
import json
import re


TOOL_INSTRUCTIONS = (
    "You can use two tools. multiply returns a * b, and divide returns a / b. "
    "If a tool is needed, reply with one tagged JSON object in this exact format: "
    '<tool>{"name":"multiply","arguments":{"a":2,"b":3}}</tool>. '
    "Once you receive the tool result, give a plain-text final answer."
)


def multiply(a, b):
    return a * b


def divide(a, b):
    return a / b


TOOLS = {"multiply": multiply, "divide": divide}

# %% [markdown]
# ## Parse and dispatch a tool request
#
# The host program owns the function registry and checks the tool name and its arguments before dispatch. This example demonstrates one request and one result using a simple tag format.

# %%
def parse_tool_request(reply):
    match = re.fullmatch(r"\s*<tool>\s*(.*?)\s*</tool>\s*", reply, flags=re.DOTALL)
    if match is None:
        return None

    request = json.loads(match.group(1))
    if not isinstance(request, dict) or set(request) != {"name", "arguments"}:
        raise ValueError("Use a tool name and an arguments object.")

    name, arguments = request["name"], request["arguments"]
    if not isinstance(name, str) or name not in TOOLS:
        raise ValueError("Unknown tool name.")
    if not isinstance(arguments, dict) or set(arguments) != {"a", "b"}:
        raise ValueError("Supply the two arguments a and b.")
    if any(type(value) not in (int, float) for value in arguments.values()):
        raise ValueError("Tool arguments must be numbers.")

    return name, arguments


def answer_with_tool(question, generate):
    messages = [{"role": "user", "content": f"{TOOL_INSTRUCTIONS}\n\n{question}"}]
    reply = generate(messages)
    messages.append({"role": "assistant", "content": reply})

    try:
        request = parse_tool_request(reply)
        if request is None:
            return reply

        name, arguments = request
        result = json.dumps({"tool": name, "result": TOOLS[name](**arguments)})
    except (ValueError, ArithmeticError) as error:
        result = json.dumps({"error": str(error)})

    messages.append({
        "role": "user",
        "content": f"Tool result {result}\nGive your final answer in plain text.",
    })
    return generate(messages)

# %% [markdown]
# ## Connect to a model
#
# Supply a callback that wraps your chat model. The callback can also be replaced with a stub when studying the tool call and response sequence.

# %%
# Assuming chat_turn, model, and tokenizer from the generation template:
# def generate(messages):
#     return chat_turn(model, tokenizer, messages)
#
# print(answer_with_tool("What is 18 divided by 3?", generate))
