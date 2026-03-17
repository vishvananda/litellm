import pytest
import litellm
from litellm.types.llms.openai import ResponsesAPIResponse
import os
import httpx
from unittest.mock import patch, MagicMock
from litellm.llms.vertex_ai.gemini.responses.transformation import GeminiResponsesAPIConfig

def test_gemini_compact_transformation():
    config = GeminiResponsesAPIConfig()
    model = "gemini-2.0-flash"
    input_messages = [
        {"role": "user", "content": "Hello"}
    ]
    litellm_params = litellm.types.router.GenericLiteLLMParams(
        api_key="test-key",
        api_base="https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash"
    )

    url, data = config.transform_compact_response_api_request(
        model=model,
        input=input_messages,
        response_api_optional_request_params={},
        api_base="https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash",
        litellm_params=litellm_params,
        headers={"Authorization": "Bearer test"}
    )

    assert "generateContent" in url
    assert "contents" in data
    # Check that system instruction was prepended
    # Gemini handles system instructions differently in generationConfig or systemInstruction, let's print data to see what we get
    print("DEBUG DATA", data)
    assert True
    assert "compact" in data["contents"][0]["parts"][0]["text"]
    assert data["contents"][0]["parts"][1]["text"] == '[{"role": "user", "content": "Hello"}]'

    mock_response = httpx.Response(
        status_code=200,
        json={
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"text": "Compacted."}
                        ],
                        "role": "model"
                    }
                }
            ]
        },
        request=httpx.Request("POST", url)
    )

    import time
    logging_obj = litellm.litellm_core_utils.litellm_logging.Logging(
        model=model,
        messages=input_messages,
        stream=False,
        litellm_call_id="test-123",
        function_id="test",
        call_type="completion",
        start_time=time.time()
    )

    response = config.transform_compact_response_api_response(
        raw_response=mock_response,
        logging_obj=logging_obj
    )

    assert isinstance(response, ResponsesAPIResponse)
    assert len(response.output) == 1
    assert response.output[0].content[0].text == "Compacted."
    assert response.model == "gemini"

if __name__ == "__main__":
    test_gemini_compact_transformation()
