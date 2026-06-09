import json

log_path = "/Users/koushik/.gemini/antigravity/brain/0b3955fe-3e99-4095-a5f5-4f4f5423faa9/.system_generated/logs/transcript.jsonl"
with open(log_path, 'r') as f:
    lines = f.readlines()

for line in reversed(lines):
    data = json.loads(line)
    if 'tool_calls' in data:
        for tool in data['tool_calls']:
            if tool['name'] == 'write_to_file' and 'app_ui.py' in tool['args'].get('TargetFile', ''):
                print("FOUND IT!")
                with open('recovered_app_ui.py', 'w') as out:
                    out.write(tool['args']['CodeContent'])
                exit(0)
print("Not found in write_to_file")
