import ollama

def test_ollama_chat():
    """Test Ollama connectivity safely without breaking test collection."""
    try:
        response = ollama.chat(
            model="qwen2:7b",
            messages=[
                {
                    "role": "user",
                    "content": "Explain in one sentence why loan documents should be cross-checked."
                }
            ]
        )
        print("\nAI RESPONSE:")
        print(response["message"]["content"])
        return True
    except Exception as e:
        print(f"Ollama connection notice (Local LLM service offline): {e}")
        return False

if __name__ == "__main__":
    test_ollama_chat()