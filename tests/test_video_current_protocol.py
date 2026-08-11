import asyncio
from io import BytesIO
import json
from unittest.mock import patch

import pytest

from PIL import Image

from doubao2api.client import (
    DoubaoChatClient,
    DoubaoChatError,
    DoubaoRateLimitError,
    _image_dimensions,
    _raise_if_video_membership_required,
    _raise_if_video_response_rejected,
    _unwatermarked_fallback_url,
    _video_info_data,
    _walk_json_values,
)
from urllib.parse import parse_qs, urlparse


def test_video_risk_control_code_is_not_flattened_to_generic_failure() -> None:
    with pytest.raises(DoubaoRateLimitError) as exc_info:
        _raise_if_video_response_rejected({
            "error_code": 710022004,
            "error_msg": "verify",
            "extra": {"decision": '{"type":"verify"}'},
        })

    assert exc_info.value.code == 710022004
    assert exc_info.value.verify_data == '{"type":"verify"}'


def test_paid_tier_text_is_not_misclassified_as_pending_video() -> None:
    with pytest.raises(DoubaoChatError, match="doubao_membership_required"):
        _raise_if_video_membership_required(
            {"content": "这是专业版加强套餐专属能力，开通加强套餐，我就能继续为你服务。"}
        )


def test_real_person_reference_rejection_preserves_actionable_provider_text() -> None:
    with pytest.raises(DoubaoChatError) as exc_info:
        _raise_if_video_response_rejected(
            {
                "content": (
                    "出于肖像保护考虑，Seedance 2.0 暂不支持上传真人脸素材作为参考。"
                    "你可以试试换张参考图或者文生视频。"
                )
            }
        )

    assert getattr(exc_info.value, "code") == "doubao_face_ref_unsupported"
    assert "肖像保护" in getattr(exc_info.value, "public_message")


def test_image_upload_geometry_uses_the_real_source_dimensions() -> None:
    buffer = BytesIO()
    Image.new("RGB", (1122, 1402), color="white").save(buffer, format="PNG")

    assert _image_dimensions(buffer.getvalue()) == (1122, 1402)


def test_walk_json_values_decodes_nested_sse_event_data() -> None:
    envelope = {
        "event_type": 2001,
        "event_data": json.dumps(
            {
                "ack": {"conversation_id": "38435732102776322"},
                "message": {
                    "content": json.dumps(
                        {
                            "result": {
                                "video_url": "https://cdn.example.test/result.mp4",
                                "duration": 4,
                            }
                        }
                    )
                },
            }
        ),
    }

    objects = [item for item in _walk_json_values(envelope) if isinstance(item, dict)]

    assert any(item.get("conversation_id") == "38435732102776322" for item in objects)
    assert any(
        item.get("video_url") == "https://cdn.example.test/result.mp4"
        for item in objects
    )


def test_walk_json_values_ignores_invalid_serialized_json() -> None:
    envelope = {"event_data": "{not-json", "safe": {"conversation_id": "ok"}}

    objects = [item for item in _walk_json_values(envelope) if isinstance(item, dict)]

    assert any(item.get("conversation_id") == "ok" for item in objects)


def test_unwatermarked_fallback_url_uses_current_web_contract() -> None:
    result = _unwatermarked_fallback_url(
        "https://example.snssdk.com/video?key_seed=abc&force_fids=preview&signed=value"
    )
    query = parse_qs(urlparse(result).query)

    assert query["key_seed"] == ["abc"]
    assert query["signed"] == ["value"]
    assert query["channel"] == ["no"]
    assert query["codec_type"] == ["8"]
    assert query["logo_type"] == ["unwatermarked"]
    assert "force_fids" not in query


def test_video_info_data_accepts_nested_current_envelope() -> None:
    data = {"key_seed": "seed", "video_list": {"main": {"main_url": "token"}}}

    assert _video_info_data({"data": {"video_info": {"data": data}}}) == data


class _SseContent:
    def __init__(self, lines: list[bytes]) -> None:
        self._lines = lines

    def __aiter__(self):
        self._iterator = iter(self._lines)
        return self

    async def __anext__(self) -> bytes:
        try:
            return next(self._iterator)
        except StopIteration as exc:
            raise StopAsyncIteration from exc


class _Response:
    status = 200

    def __init__(self, content: _SseContent) -> None:
        self.content = content

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return None


class _JsonResponse(_Response):
    def __init__(self, body: dict) -> None:
        super().__init__(_SseContent([]))
        self._body = body

    async def text(self) -> str:
        return json.dumps(self._body)


class _Session:
    def __init__(self, response: _Response) -> None:
        self.response = response
        self.request_data: bytes | None = None

    def post(self, _url, *, data, **_kwargs):
        self.request_data = data
        return self.response


def test_current_video_payload_matches_web_contract_shape() -> None:
    event = {
        "event_type": 2001,
        "event_data": json.dumps({"ack": {"conversation_id": "38435732102776322"}}),
    }
    session = _Session(
        _Response(
            _SseContent(
                [f"data: {json.dumps(event)}\n".encode(), b"\n"]
            )
        )
    )
    client = DoubaoChatClient(
        cookies={"sessionid": "test"},
        ms_token="",
        fp="verify_test",
        captcha_handler=None,
    )
    client._session = session
    with patch("doubao2api.client.time.time", return_value=1784995847.869):
        result = asyncio.run(
            client.generate_video_current(
                "竖屏公园",
                ratio="9:16",
                duration=4,
            )
        )

    payload = json.loads((session.request_data or b"").decode())

    assert result.conversation_id == "38435732102776322"
    assert payload["client_meta"]["last_message_index"] is None
    assert payload["option"]["create_time_ms"] == 1784995847869
    assert payload["option"]["recovery_option"]["req_create_time_sec"] == 1784995847
    assert payload["option"]["message_storage_type"] == 0
    assert payload["ext"]["fp"] == "verify_test"
    assert payload["ext"]["conversation_init_option"] == '{"need_ack_conversation":true}'
    assert payload["user_context"] == []
    assert json.loads(payload["chat_ability"]["ability_param"]) == {
        "ratio": "9:16",
        "model": "seedance_v2.0_mini",
        "duration": 4,
    }


def test_current_video_payload_includes_ten_reference_attachments() -> None:
    event = {
        "event_type": 2001,
        "event_data": json.dumps({"ack": {"conversation_id": "38435732102776323"}}),
    }
    session = _Session(
        _Response(_SseContent([f"data: {json.dumps(event)}\n".encode(), b"\n"]))
    )
    client = DoubaoChatClient(
        cookies={"sessionid": "test"},
        ms_token="",
        fp="verify_test",
        captcha_handler=None,
    )
    client._session = session

    asyncio.run(
        client.generate_video_current(
            "让参考人物在公园里行走",
            ratio="9:16",
            duration=4,
            image_attachments=[{
                "uri": f"tos-cn-i-demo/reference-{index}.png",
                "cdn_url": f"https://cdn.example.test/reference-{index}.png",
                "name": f"reference-{index}.png",
                "format": "png",
                "width": "720",
                "height": "1280",
            } for index in range(10)],
        )
    )

    payload = json.loads((session.request_data or b"").decode())
    blocks = payload["messages"][0]["content_block"]
    assert [block["block_type"] for block in blocks] == [*[10052] * 10, 10000]
    attachments = [
        block["content"]["attachment_block"]["attachments"][0]
        for block in blocks[:-1]
    ]
    assert len(attachments) == 10
    assert all(attachment["type"] == 1 for attachment in attachments)
    assert [attachment["image"]["uri"] for attachment in attachments] == [
        f"tos-cn-i-demo/reference-{index}.png" for index in range(10)
    ]
    assert attachments[-1]["image"]["uri"] == "tos-cn-i-demo/reference-9.png"
    assert attachments[-1]["image"]["image_ori"] == {
        "url": "",
        "width": 720,
        "height": 1280,
        "format": "",
        "url_formats": {},
    }
    assert attachments[-1]["review_state"] == 1
    assert attachments[-1]["upload_status"] == 1
    assert attachments[-1]["progress"] == 100
    visible_prompt = blocks[-1]["content"]["text_block"]["text"]
    assert visible_prompt.startswith("生成视频：")
    assert "@image1 到 @image10" in visible_prompt


def test_current_video_payload_rejects_more_than_ten_reference_attachments() -> None:
    client = DoubaoChatClient(
        cookies={"sessionid": "test"},
        ms_token="",
        fp="verify_test",
        captcha_handler=None,
    )

    with pytest.raises(Exception, match="at most 10"):
        asyncio.run(
            client.generate_video_current(
                "竖屏公园",
                image_attachments=[{"uri": str(index)} for index in range(11)],
            )
        )


def test_empty_video_poll_preserves_conversation_id() -> None:
    session = _Session(_JsonResponse({"data": {"messages": []}}))
    client = DoubaoChatClient(
        cookies={"sessionid": "test"},
        ms_token="",
        fp="verify_test",
        captcha_handler=None,
    )
    client._session = session

    result = asyncio.run(client.fetch_generated_videos("38435732102776322"))

    assert result.videos == []
    assert result.conversation_id == "38435732102776322"
