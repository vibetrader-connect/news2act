import json
import urllib.error
import urllib.request
from datetime import datetime

## OLLAMA configuration
OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "qwen3:4b-instruct"


## Define your tools here
def get_current_time() -> str: return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

TOOL_MAP = {"get_current_time": get_current_time, "nothing": None}

tool_schema = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Return the current system time in YYYY-MM-DD HH:MM:SS format.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    }
]



#System prompt for the agent
SYSTEM_PROMPT = ("You are a helpful assistant,that can execute tool commands, provide the current system time." 
"Always confirm what you did clearly after executing a command." 
"If you encounter an error, provide a clear error message."        
"call the appropriate tool. After receiving the tool output, summarize the result clearly.")

messages = [{"role": "system", "content": SYSTEM_PROMPT}]

#== run agent
def run_agent(messages: str) -> str:
    """Send user input to the Ollama model and return the response."""
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "tools": tool_schema, #JSON representation of the tools
        "stream": False,  # Disable streaming to receive a single JSON response
    }
    data = json.dumps(payload).encode("utf-8")
    print(f"Sending request to Ollama API: {payload}")
    req = urllib.request.Request(
                                OLLAMA_URL, 
                                data=data, 
                                headers={"Content-Type": "application/json"},
                                method="POST"
                                )

    try:
        with urllib.request.urlopen(req) as response:
            result = json.loads(response.read().decode("utf-8"))
            # /api/chat returns text inside message -> content
            print(f"Raw response from Ollama API: {result}")
            return result
            #return result.get("message", {}).get("content", "")
            
    except Exception as e:
        print(f"Error communicating with Ollama API: {e}")

if __name__ == "__main__":
    while True:
        user_input = input("Enter your command (or 'exit' to quit): ")
        if user_input.lower() == "exit":
            break
        messages.append({"role": "user", "content": user_input})
        response = run_agent(messages)
        assistant_message = response.get("message", {})
        #print(f"RAW message: {assistant_message}")
        use_tools = assistant_message.get("tool_calls", [])
        if use_tools:
            tname = use_tools[0].get("function", {})
            func_name = tname.get("name", {})
            func_args = tname.get("arguments", {})
            print(f"Tool calls detected: {tname}")            
            # Look up the Python function in TOOLS_MAP and call it with unpacked **kwargs
            if func_name in TOOL_MAP and TOOL_MAP[func_name]:
                tool_output = TOOL_MAP[func_name](**func_args)
            else:
                tool_output = f"Error: Tool '{func_name}' not found."
            
            tool_message = {
                "role": "tool",
                "name": func_name,
                "content": str(tool_output)
            }

            previous_assistant_message = {
                "role": assistant_message.get("role", "assistant"),
                "content": assistant_message.get("content", "")
            }

            messages.append(previous_assistant_message)
            messages.append(tool_message)
            response = run_agent(messages)
            #print(f"RAW+TOOL message: {assistant_message}")
            assistant_message = response.get("message", {})
        print("="*80)
        print(f"Agent Response: {assistant_message.get('content', '')}")
        print("="*80)
