import json
import time
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union, cast

import httpx

import litellm
from litellm._logging import verbose_logger
from litellm.litellm_core_utils.core_helpers import process_response_headers
from litellm.llms.base_llm.responses.transformation import BaseResponsesAPIConfig
from litellm.types.responses.main import (
    GenericResponseOutputItem,
    OutputText,
)
from litellm.types.llms.openai import (
    ResponseInputParam,
    ResponsesAPIOptionalRequestParams,
    ResponsesAPIResponse,
    ResponsesAPIStreamingResponse,
)
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import LlmProviders

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as _LiteLLMLoggingObj

    LiteLLMLoggingObj = _LiteLLMLoggingObj
else:
    LiteLLMLoggingObj = Any

class GeminiResponsesAPIConfig(BaseResponsesAPIConfig):
    @property
    def custom_llm_provider(self) -> LlmProviders:
        return LlmProviders.GEMINI

    def get_supported_openai_params(self, model: str) -> list:
        return [
            "input",
            "model",
            "extra_headers",
            "extra_query",
            "extra_body",
            "timeout",
        ]

    def map_openai_params(
        self,
        response_api_optional_params: ResponsesAPIOptionalRequestParams,
        model: str,
        drop_params: bool,
    ) -> Dict:
        """No mapping applied"""
        return dict(response_api_optional_params)

    def validate_environment(
        self, headers: dict, model: str, litellm_params: Optional[GenericLiteLLMParams]
    ) -> dict:
        litellm_params = litellm_params or GenericLiteLLMParams()
        api_key = (
            litellm_params.api_key
            or litellm.api_key
            or litellm.gemini_key
            or litellm.secret_managers.main.get_secret_str("GEMINI_API_KEY")
        )
        if api_key:
            headers["x-goog-api-key"] = api_key
        return headers

    def get_complete_url(
        self,
        api_base: Optional[str],
        litellm_params: dict,
    ) -> str:
        api_base = (
            api_base
            or litellm.api_base
            or litellm.secret_managers.main.get_secret_str("GEMINI_API_BASE")
            or "https://generativelanguage.googleapis.com/v1beta"
        )
        model = litellm_params.get("model", "")
        # Remove trailing slashes
        api_base = api_base.rstrip("/")
        # For gemini, url is api_base/models/model:generateContent
        if "models/" not in api_base and model:
            api_base = f"{api_base}/models/{model}"
        return api_base

    def transform_responses_api_request(
        self,
        model: str,
        input: Union[str, ResponseInputParam],
        response_api_optional_request_params: Dict,
        litellm_params: GenericLiteLLMParams,
        headers: dict,
    ) -> Dict:
        raise NotImplementedError("Transform responses API request not implemented for Gemini")

    def transform_response_api_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> ResponsesAPIResponse:
        raise NotImplementedError("Transform responses API response not implemented for Gemini")

    def transform_streaming_response(
        self,
        model: str,
        parsed_chunk: dict,
        logging_obj: LiteLLMLoggingObj,
    ) -> ResponsesAPIStreamingResponse:
        raise NotImplementedError("Transform streaming response not implemented for Gemini")

    def transform_delete_response_api_request(
        self,
        response_id: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: dict,
    ) -> Tuple[str, Dict]:
        raise NotImplementedError("Transform delete response API request not implemented for Gemini")

    def transform_delete_response_api_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> Any:
        raise NotImplementedError("Transform delete response API response not implemented for Gemini")

    def transform_get_response_api_request(
        self,
        response_id: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: dict,
    ) -> Tuple[str, Dict]:
        raise NotImplementedError("Transform get response API request not implemented for Gemini")

    def transform_get_response_api_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> ResponsesAPIResponse:
        raise NotImplementedError("Transform get response API response not implemented for Gemini")

    def transform_list_input_items_request(
        self,
        response_id: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: dict,
        after: Optional[str] = None,
        before: Optional[str] = None,
        include: Optional[List[str]] = None,
        limit: int = 20,
        order: str = "desc",
    ) -> Tuple[str, Dict]:
        raise NotImplementedError("Transform list input items request not implemented for Gemini")

    def transform_list_input_items_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> Dict:
        raise NotImplementedError("Transform list input items response not implemented for Gemini")

    def transform_cancel_response_api_request(
        self,
        response_id: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: dict,
    ) -> Tuple[str, Dict]:
        raise NotImplementedError("Transform cancel response API request not implemented for Gemini")

    def transform_cancel_response_api_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> ResponsesAPIResponse:
        raise NotImplementedError("Transform cancel response API response not implemented for Gemini")

    def transform_compact_response_api_request(
        self,
        model: str,
        input: Union[str, ResponseInputParam],
        response_api_optional_request_params: Dict,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: dict,
    ) -> Tuple[str, Dict]:
        """
        Gemini does not have a native compact endpoint so we use a custom prompt
        to implement a faux-compaction and return the compacted data.
        """
        # We need to construct a message asking the model to summarize/compact the input conversation
        system_instruction = (
            "You are a helpful assistant that compacts conversations. "
            "Please read the following conversation and provide a compact summary of it. "
            "Your summary should capture all the essential information, context, and decisions made in the conversation, "
            "while removing redundant or less important details."
        )

        messages = [
            {"role": "system", "content": system_instruction},
        ]

        # Format the input properly for the message
        if isinstance(input, str):
            messages.append({"role": "user", "content": input})
        elif isinstance(input, list):
            content_str = json.dumps(input)
            messages.append({"role": "user", "content": content_str})
        else:
            messages.append({"role": "user", "content": str(input)})

        # Use gemini's standard config to transform the message
        gemini_config = litellm.GoogleAIStudioGeminiConfig()
        content = gemini_config._transform_messages(messages=messages, model=model)

        data = {
            "contents": content
        }

        url = f"{api_base}:generateContent"

        return url, data

    def transform_compact_response_api_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> ResponsesAPIResponse:
        """
        Transform the compact response API response into a ResponsesAPIResponse
        """
        try:
            raw_response_json = raw_response.json()
        except Exception:
            raise litellm.exceptions.APIError(
                message=raw_response.text,
                llm_provider="gemini",
                status_code=raw_response.status_code,
            )

        # Extract the generated text from Gemini's response format
        compacted_text = ""
        if "candidates" in raw_response_json and len(raw_response_json["candidates"]) > 0:
            candidate = raw_response_json["candidates"][0]
            if "content" in candidate and "parts" in candidate["content"]:
                parts = candidate["content"]["parts"]
                for part in parts:
                    if "text" in part:
                        compacted_text += part["text"]

        output_text = OutputText(
            type="output_text",
            text=compacted_text,
            annotations=None
        )

        output_item = GenericResponseOutputItem(
            type="message",
            id=f"msg_{int(time.time())}",
            status="completed",
            role="assistant",
            content=[output_text]
        )

        response = ResponsesAPIResponse(
            id=f"resp_{int(time.time())}",
            created_at=int(time.time()),
            output=[output_item],
            model="gemini",
            object="response",
        )

        return response
