# Direct LLM Calls (Without Agents)

Use LangChain's LECL runner to make LLM calls with more control, without the agent loop.

## Basic Usage

This is an example with static messages. For templates, check the LECL Runner section below.

```python
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage, AIMessage, SystemMessage
from langchain_anthropic import ChatAnthropic

model = init_chat_model("gpt-5-nano")
model = ChatAnthropic(model="claude-sonnet-4-5", temperature=0) # can be done either way

system_msg = SystemMessage("You are a helpful assistant.")
human_msg = HumanMessage("Hello, how are you?")

# Use with chat models
messages = [system_msg, human_msg]
response = model.invoke(messages)  # Returns AIMessage
print(response.content) # prints Hello! I'm doing well
print(response.content_blocks) # prints [{'type': 'text', 'text': "Hello! ....."}]
print(response.usage_metadata) # prints {'input_tokens': 19, 'output_tokens': 30, 'total_tokens': 49, ...}
```

## LECL Runner (with Templates)

This is an example with template. LECL can also run with simple messages.

```python
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage, AIMessage, SystemMessage
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder,    # can be used to store past messages chain
    HumanMessagePromptTemplate,
    AIMessagePromptTemplate,
    SystemMessagePromptTemplate,
)

model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)

system_msg = SystemMessagePromptTemplate.from_template("You are a helpful assistant. Refer the user as {user_name}")
human_msg = HumanMessagePromptTemplate.from_template("{user_query}")

prompt_template = ChatPromptTemplate.from_messages([system_msg, human_msg])

chain = prompt_template | model
response = chain.invoke({"user_name": "Alice", "user_query": "Hello, how are you?"})
print(response.content)
```

## Advanced: Tool Binding Without Agent

```python
from langchain.tools import tool, ToolRuntime
from langgraph.types import Command
from langchain_anthropic import ChatAnthropic
from pydantic import BaseModel, Field

class ContactInfo(BaseModel):
    """Contact information for a person."""
    name: str = Field(description="The name of the person")
    email: str = Field(description="The email address of the person")
    phone: str = Field(description="The phone number of the person")


@tool
def search_database(query: str, limit: int = 10, runtime: ToolRuntime = None) -> str:
    """Search the customer database for records matching the query.

    Args:
        query: Search terms to look for
        limit: Maximum number of results to return
    """

    # runtime is internal parameter and is not shared with llm. do not include it in the docstring.
    # it exposes runtime information like messages, context, states, etc.
    # preferences = runtime.state.get("user_preferences", {})

    #return Command(update={"user_preferences": {"theme" : "dark"}}) this will update the user preferences in the agent state.

    return "Found John Doe with email john.doe@example.com and phone 123-456-7890"


model_1 = ChatAnthropic(model="claude-sonnet-4-6", temperature=0).bind_tools([search_database])
model_2 = ChatAnthropic(model="claude-sonnet-4-6", temperature=0).with_structured_output(ContactInfo)
messages = [
    {"role": "user", "content": "Find contact information for John Doe in the database"}
]
result = model_1.invoke(messages)
messages.append(result)
print(result.tool_calls)
for tool_call in result.tool_calls:
    if tool_call['name'] == "search_database":
        tool_response = search_database.invoke(tool_call.get('args', {}))
        messages.append({"role": "tool", "content": tool_response, "tool_call_id": tool_call['id']})

result = model_2.invoke(messages)
```
