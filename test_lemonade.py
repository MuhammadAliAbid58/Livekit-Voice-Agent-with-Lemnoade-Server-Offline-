import requests
import json

BASE_URL = "http://localhost:13305/v1"
HEADERS = {
    "Authorization": "Bearer local-dev",
    "Content-Type": "application/json"
}

def test_connectivity():
    print("--- 1. Testing System Models Availability ---")
    try:
        response = requests.get(f"{BASE_URL}/models", headers=HEADERS, timeout=5)
        if response.status_code == 200:
            print("✅ Successfully connected to Lemonade API endpoint.")
            models = [m['id'] for m in response.json().get('data', [])]
            print(f"   Available Models: {models}\n")
        else:
            print(f"❌ Failed to fetch models. Status: {response.status_code}\n")
            return
    except Exception as e:
        print(f"❌ Connection refused. Is Lemonade running on port 13305? Error: {e}\n")
        return

    print("--- 2. Testing LLM (LiquidAI LFM) Chat Completion ---")
    llm_payload = {
        "model": "LFM2.5-1.2B-Instruct-GGUF",
        "messages": [{"role": "user", "content": "Hello! Respond with exactly the word 'Ready'."}],
        "max_tokens": 10
    }
    try:
        res = requests.post(f"{BASE_URL}/chat/completions", headers=HEADERS, json=llm_payload, timeout=10)
        if res.status_code == 200:
            reply = res.json()['choices'][0]['message']['content'].strip()
            print(f"✅ LLM Response: \"{reply}\"\n")
        else:
            print(f"❌ LLM Error {res.status_code}: {res.text}\n")
    except Exception as e:
        print(f"❌ LLM Request failed: {e}\n")

    print("--- 3. Testing TTS (Kokoro) PCM Streaming Audio ---")
    tts_payload = {
        "model": "kokoro-v1",
        "input": "Connection test.",
        "voice": "alloy",
        "response_format": "pcm"
    }
    try:
        res = requests.post(f"{BASE_URL}/audio/speech", headers=HEADERS, json=tts_payload, timeout=10, stream=True)
        if res.status_code == 200:
            # Read a small chunk of bytes to verify data stream presence
            audio_chunk = res.raw.read(100)
            if len(audio_chunk) > 0:
                print(f"✅ TTS Stream active. Received raw {len(audio_chunk)} PCM bytes successfully.\n")
            else:
                print("❌ TTS returned an empty stream response.\n")
        else:
            print(f"❌ TTS Error {res.status_code}: {res.text}\n")
    except Exception as e:
        print(f"❌ TTS Request failed: {e}\n")

if __name__ == "__main__":
    test_connectivity()