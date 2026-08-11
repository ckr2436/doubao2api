import asyncio
import inspect
import json

import pytest

import scripts.context_generate as context_generate
from scripts.context_generate import _failure_result
from scripts.context_generate import _risk_result
from scripts.context_generate import _browser_cookies
from scripts.context_generate import _poll_progress_diagnostic
from scripts.context_generate import _duration_slider_index
from scripts.context_generate import _configure_ai_video
from scripts.context_generate import DOUBAO_AI_CREATE_URL
from scripts.context_generate import _video_prompt_for_ui
from scripts.context_generate import _managed_doubao_page
from scripts.context_generate import _editor_text
from scripts.context_generate import _dismiss_video_composer_overlays
from scripts.context_generate import _video_editor_geometry_score
from scripts.context_generate import _navigate_ai_creation
from scripts.context_generate import _validate_page_video_request
from scripts.context_generate import _payload_contains_text
from scripts.context_generate import _send_button_geometry_matches
from scripts.context_generate import _submit_video_composer
from scripts.context_generate import _wait_for_remote_video_start
from scripts.context_generate import _wait_for_page_owned_submit_outcome
from doubao2api.client import VideoGenerationResult
from doubao2api.client import DoubaoChatClient
from doubao2api.client import DoubaoRateLimitError


def test_browser_cookies_restore_doubao_parent_domain_scope():
    cookies = _browser_cookies(
        [
            {
                "name": "sessionid",
                "value": "secret-value",
                "domain": "doubao.com",
                "path": "/",
            }
        ]
    )

    assert cookies[0]["domain"] == ".doubao.com"


def test_page_owned_submit_wait_detects_captcha_before_slow_response():
    class SlowRequest:
        async def response(self):
            await asyncio.sleep(60)

    class Locator:
        async def count(self):
            return 1

    class Page:
        url = DOUBAO_AI_CREATE_URL

        def locator(self, _selector):
            return Locator()

        async def wait_for_timeout(self, _milliseconds):
            await asyncio.sleep(0)

    with pytest.raises(DoubaoRateLimitError) as raised:
        asyncio.run(
            _wait_for_page_owned_submit_outcome(
                submitted_request=SlowRequest(),
                page=Page(),
                prompt="test",
                timeout_seconds=90,
            )
        )

    assert raised.value.code == 710022004


def test_risk_control_results_distinguish_captcha_from_cooldown():
    assert _risk_result(DoubaoRateLimitError(710022004, "verify")) == {
        "status": "captcha_required",
        "error_code": 710022004,
    }
    assert _risk_result(DoubaoRateLimitError(710022002, "limited")) == {
        "status": "failed",
        "error": "Doubao account is temporarily rate limited",
        "error_code": "doubao_risk_rate_limited",
        "diagnostic": "risk_code=710022002",
    }


def test_quota_diagnostic_becomes_stable_capacity_error():
    result = _failure_result(
        RuntimeError('diagnostic={"response_flags":["quota","video"]}')
    )

    assert result == {
        "status": "failed",
        "error": "Doubao account quota is temporarily exhausted",
        "error_code": "doubao_quota_exhausted",
    }


def test_auth_failure_does_not_look_like_capacity_exhaustion():
    assert _failure_result(RuntimeError("upstream returned (401)")) == {
        "status": "auth_required"
    }


def test_browser_target_close_becomes_rotatable_pool_error():
    result = _failure_result(
        RuntimeError("Target page, context or browser has been closed")
    )

    assert result["error_code"] == "doubao_browser_unstable"


def test_missing_video_composer_becomes_rotatable_pool_error():
    result = _failure_result(
        RuntimeError("Doubao video composer did not become ready")
    )

    assert result["error_code"] == "doubao_composer_unavailable"


def test_current_composer_send_button_geometry_accepts_only_right_icon_control():
    editor = {"x": 620, "y": 1100, "width": 960, "height": 24}

    assert _send_button_geometry_matches(
        editor_box=editor,
        button_box={"x": 1550, "y": 1098, "width": 36, "height": 36},
        text="",
        disabled=False,
    )
    assert not _send_button_geometry_matches(
        editor_box=editor,
        button_box={"x": 610, "y": 1098, "width": 36, "height": 36},
        text="",
        disabled=False,
    )
    assert not _send_button_geometry_matches(
        editor_box=editor,
        button_box={"x": 1420, "y": 1140, "width": 92, "height": 32},
        text="更多",
        disabled=False,
    )


def test_current_composer_submits_with_visible_send_button():
    calls = []

    class Editor:
        async def click(self):
            calls.append("click")

        async def press(self, key):
            calls.append(("press", key))

    class SendButton:
        async def click(self, **kwargs):
            calls.append(("send", kwargs.get("timeout")))

    asyncio.run(
        _submit_video_composer(Editor(), send_button=SendButton())
    )

    assert calls == ["click", ("send", 5_000)]


def test_current_composer_enter_fallback_stays_bounded():
    calls = []

    class Editor:
        async def click(self):
            calls.append("click")

        async def press(self, key):
            calls.append(("press", key))

    asyncio.run(_submit_video_composer(Editor()))

    assert calls == ["click", ("press", "Enter")]


def test_submit_keeps_profile_alive_until_video_progress_exists():
    sleeps = []

    class Page:
        async def wait_for_timeout(self, value):
            sleeps.append(value)

    class Client:
        def __init__(self):
            self.calls = 0
            self.last_video_raw = ""

        async def fetch_generated_videos(self, conversation_id):
            assert conversation_id == "conversation-1"
            self.calls += 1
            if self.calls == 1:
                self.last_video_raw = (
                    '{"downlink_body":{"pull_singe_chain_downlink_body":'
                    '{"messages":[{"user_type":1},{"user_type":2,'
                    '"content":""}]}}}'
                )
            else:
                self.last_video_raw = (
                    '{"downlink_body":{"pull_singe_chain_downlink_body":'
                    '{"messages":[{"user_type":1},{"user_type":2,'
                    '"content":"generating"}]}}}'
                )
            return VideoGenerationResult(conversation_id=conversation_id)

    client = Client()
    result = asyncio.run(
        _wait_for_remote_video_start(
            client=client,
            page=Page(),
            result=VideoGenerationResult(conversation_id="conversation-1"),
            attempts=4,
            interval_ms=250,
        )
    )

    assert result.conversation_id == "conversation-1"
    assert client.calls == 2
    assert sleeps == [250, 250]


def test_submit_preserves_silent_conversation_after_bounded_hold():
    class Page:
        async def wait_for_timeout(self, _value):
            return None

    class Client:
        last_video_raw = (
            '{"downlink_body":{"pull_singe_chain_downlink_body":'
            '{"messages":[{"user_type":1},{"user_type":2,'
            '"content":""}]}}}'
        )

        async def fetch_generated_videos(self, conversation_id):
            return VideoGenerationResult(conversation_id=conversation_id)

    result = asyncio.run(
        _wait_for_remote_video_start(
            client=Client(),
            page=Page(),
            result=VideoGenerationResult(conversation_id="conversation-2"),
            attempts=2,
            interval_ms=250,
        )
    )

    assert result.conversation_id == "conversation-2"
    assert result.videos == []


def test_run_passes_bounded_post_submit_observation_to_browser_submit(monkeypatch):
    captured = {}

    class Client:
        def __init__(self, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

    async def submit(**kwargs):
        captured.update(kwargs)
        return VideoGenerationResult(
            conversation_id="38436222074597378",
            submission_contract={
                "surface": "ai_creation",
                "ability_type": 17,
                "model": "seedance_v2.0_mini",
                "ratio": "9:16",
                "duration": 4,
                "reference_count": 0,
            },
        )

    monkeypatch.setattr(context_generate, "DoubaoChatClient", Client)
    monkeypatch.setattr(context_generate, "_submit_video_in_browser", submit)

    result = asyncio.run(
        context_generate._run(
            {
                "action": "submit",
                "cookies": [{"name": "sessionid", "value": "valid"}],
                "prompt": "A short vertical park scene.",
                "ratio": "9:16",
                "duration": 4,
                "browser_cdp_url": "http://127.0.0.1:9230",
                "post_submit_observe_seconds": 7,
            }
        )
    )

    assert result == {
        "status": "submitted",
        "conversation_id": "38436222074597378",
        "submission_contract": {
            "surface": "ai_creation",
            "ability_type": 17,
            "model": "seedance_v2.0_mini",
            "ratio": "9:16",
            "duration": 4,
            "reference_count": 0,
        },
    }
    assert captured["post_submit_observe_seconds"] == 7


def test_run_restores_saved_session_into_managed_profile(monkeypatch):
    captured = {}

    class Client:
        def __init__(self, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

    async def restore(**kwargs):
        captured.update(kwargs)
        return {"status": "restored"}

    monkeypatch.setattr(context_generate, "DoubaoChatClient", Client)
    monkeypatch.setattr(context_generate, "_restore_browser_session", restore)

    result = asyncio.run(
        context_generate._run(
            {
                "action": "restore_session",
                "cookies": [{"name": "sessionid", "value": "saved"}],
                "browser_cdp_url": "http://127.0.0.1:9230",
            }
        )
    )

    assert result == {"status": "restored"}
    assert captured["browser_cdp_url"] == "http://127.0.0.1:9230"
    assert captured["raw_cookies"] == [
        {"name": "sessionid", "value": "saved"}
    ]


@pytest.mark.parametrize(("raw", "expected"), [(0, 5), (999, 15)])
def test_post_submit_observation_is_bounded(monkeypatch, raw, expected):
    captured = {}

    class Client:
        def __init__(self, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

    async def submit(**kwargs):
        captured.update(kwargs)
        return VideoGenerationResult(conversation_id="38436222074597379")

    monkeypatch.setattr(context_generate, "DoubaoChatClient", Client)
    monkeypatch.setattr(context_generate, "_submit_video_in_browser", submit)
    asyncio.run(
        context_generate._run(
            {
                "action": "submit",
                "cookies": [{"name": "sessionid", "value": "valid"}],
                "prompt": "A short vertical park scene.",
                "ratio": "9:16",
                "duration": 4,
                "browser_cdp_url": "http://127.0.0.1:9230",
                "post_submit_observe_seconds": raw,
            }
        )
    )

    assert captured["post_submit_observe_seconds"] == expected


def test_ai_creation_tolerates_only_browser_aborted_redirect(monkeypatch):
    calls = []

    class Locator:
        async def count(self):
            return 0

        @property
        def first(self):
            return self

        async def is_visible(self):
            return False

        async def wait_for(self, **kwargs):
            calls.append(("wait", kwargs.get("state")))

        async def click(self, **kwargs):
            calls.append("click")

    class Page:
        url = "about:blank"

        def get_by_role(self, *args, **kwargs):
            return Locator()

        def get_by_text(self, *args, **kwargs):
            return Locator()

        async def goto(self, *args, **kwargs):
            calls.append("goto")
            raise RuntimeError("Page.goto: net::ERR_ABORTED")

        async def wait_for_timeout(self, value):
            calls.append(("settle", value))

    async def surface_ready(page, *, timeout_ms):
        calls.append(("surface", timeout_ms))
        return True

    monkeypatch.setattr(context_generate, "_wait_video_entry_surface", surface_ready)
    asyncio.run(_navigate_ai_creation(Page()))

    assert calls == [
        "goto",
        ("settle", 1000),
        ("wait", "visible"),
        "click",
        ("surface", 60_000),
    ]


def test_video_composer_dismisses_only_known_non_contract_overlays():
    calls = []

    class Item:
        def __init__(self, label, visible):
            self.label = label
            self.visible = visible

        async def is_visible(self):
            return self.visible

        async def click(self, **kwargs):
            calls.append((self.label, kwargs.get("timeout")))

    class Locator:
        def __init__(self, items):
            self.items = items

        async def count(self):
            return len(self.items)

        def nth(self, index):
            return self.items[index]

    class Page:
        def get_by_text(self, label, *, exact):
            assert exact is True
            return Locator({
                "下次提醒我": [Item(label, True)],
                "关闭": [Item(label, False)],
            }[label])

    assert asyncio.run(_dismiss_video_composer_overlays(Page())) == ["下次提醒我"]
    assert calls == [("下次提醒我", 2_000)]


def test_reference_path_contract_accepts_ten_images(tmp_path, monkeypatch):
    monkeypatch.setattr(context_generate, "ALLOWED_REFERENCE_ROOT", tmp_path.resolve())
    paths = []
    for index in range(10):
        path = tmp_path / f"reference-{index}.png"
        path.write_bytes(f"valid-image-placeholder-{index}".encode())
        paths.append(str(path))

    assert context_generate._reference_paths(paths) == [
        (tmp_path / f"reference-{index}.png").resolve() for index in range(10)
    ]


def test_reference_path_contract_rejects_more_than_ten_images(tmp_path, monkeypatch):
    monkeypatch.setattr(context_generate, "ALLOWED_REFERENCE_ROOT", tmp_path.resolve())

    with pytest.raises(ValueError, match="at most 10"):
        context_generate._reference_paths(
            [str(tmp_path / f"reference-{index}.png") for index in range(11)]
        )


def test_reference_path_contract_rejects_duplicate_content(tmp_path, monkeypatch):
    monkeypatch.setattr(context_generate, "ALLOWED_REFERENCE_ROOT", tmp_path.resolve())
    first = tmp_path / "first.png"
    second = tmp_path / "second.png"
    first.write_bytes(b"same-reference")
    second.write_bytes(b"same-reference")

    with pytest.raises(ValueError, match="duplicates image 1"):
        context_generate._reference_paths([str(first), str(second)])


def test_poll_progress_classifies_silent_conversation_without_echoing_text():
    raw = '{"downlink_body":{"pull_singe_chain_downlink_body":{"messages":[' \
        '{"user_type":1,"content":"private prompt"},' \
        '{"user_type":2,"brief":"private summary","content":""}]}}}'

    assert _poll_progress_diagnostic(raw) == {
        "state": "silent_conversation",
        "message_count": 2,
        "bot_message_count": 1,
        "bot_content_count": 0,
        "video_model_count": 0,
        "content_rejected": False,
    }


def test_poll_progress_classifies_assistant_and_video_progress():
    assistant = '{"downlink_body":{"pull_singe_chain_downlink_body":{"messages":[' \
        '{"user_type":1},{"user_type":2,"content":"model progress"},' \
        '{"user_type":2}]}}}'
    assert _poll_progress_diagnostic(assistant)["state"] == "assistant_progress"

    ready = assistant[:-1] + ',"video_model":{}}'
    assert _poll_progress_diagnostic(ready)["state"] == "video_ready"


def test_poll_progress_counts_nested_assistant_text_without_echoing_it():
    raw = json.dumps({
        "downlink_body": {
            "pull_singe_chain_downlink_body": {
                "messages": [
                    {"user_type": 1, "content": "private prompt"},
                    {
                        "user_type": 2,
                        "content": "",
                        "content_block": [{
                            "content": {
                                "text_block": {"text": "private assistant prose"}
                            }
                        }],
                    },
                ]
            }
        }
    })

    diagnostic = _poll_progress_diagnostic(raw)

    assert diagnostic == {
        "state": "assistant_progress",
        "message_count": 2,
        "bot_message_count": 1,
        "bot_content_count": 1,
        "video_model_count": 0,
        "content_rejected": False,
    }
    assert "private assistant prose" not in json.dumps(diagnostic)


def test_poll_progress_video_node_wins_over_nested_policy_text():
    raw = json.dumps({
        "downlink_body": {
            "pull_singe_chain_downlink_body": {
                "messages": [{
                    "user_type": 2,
                    "content_block": [{
                        "content": {
                            "text_block": {"text": "版权相关限制"},
                            "video_model": {"status": "done"},
                        }
                    }],
                }]
            }
        }
    }, ensure_ascii=False)

    diagnostic = _poll_progress_diagnostic(raw)

    assert diagnostic["state"] == "video_ready"
    assert diagnostic["video_model_count"] == 1
    assert diagnostic["content_rejected"] is True


def test_poll_progress_does_not_treat_assistant_metadata_as_prose():
    raw = json.dumps({
        "downlink_body": {
            "pull_singe_chain_downlink_body": {
                "messages": [
                    {"user_type": 1, "content": "request"},
                    {
                        "user_type": 2,
                        "payload": {
                            "status": "pending",
                            "model": "seedance_v2.0_mini",
                        },
                    },
                ]
            }
        }
    })

    diagnostic = _poll_progress_diagnostic(raw)

    assert diagnostic["state"] == "silent_conversation"
    assert diagnostic["bot_content_count"] == 0


def test_poll_progress_ignores_refusal_marker_in_user_prompt():
    raw = json.dumps({
        "downlink_body": {
            "pull_singe_chain_downlink_body": {
                "messages": [
                    {"user_type": 1, "content": "不要输出版权相关限制"},
                    {"user_type": 2, "content": ""},
                ]
            }
        }
    }, ensure_ascii=False)

    diagnostic = _poll_progress_diagnostic(raw)

    assert diagnostic["content_rejected"] is False
    assert diagnostic["state"] == "silent_conversation"


def test_browser_cookie_conversion_preserves_security_attributes():
    assert _browser_cookies([{
        "name": "sessionid",
        "value": "secret",
        "domain": ".doubao.com",
        "path": "/",
        "httpOnly": True,
        "secure": True,
        "sameSite": "no_restriction",
        "expires": 0,
    }]) == [{
        "name": "sessionid",
        "value": "secret",
        "domain": ".doubao.com",
        "path": "/",
        "httpOnly": True,
        "secure": True,
        "sameSite": "None",
    }]


def test_real_video_composer_contract_preserves_duration_and_reference_order():
    assert DOUBAO_AI_CREATE_URL == "https://www.doubao.com/chat/create-image"
    assert _duration_slider_index(4) == 0
    assert _duration_slider_index(10) == 6
    assert _duration_slider_index(15) == 11
    assert _video_prompt_for_ui(
        "让角色按顺序出现",
        ratio="9:16",
        duration=8,
        reference_count=3,
    ) == "让角色按顺序出现"


def test_video_configuration_reuses_already_matching_profile_state():
    events = []

    class Locator:
        def __init__(self, name):
            self.name = name

        def filter(self, **kwargs):
            events.append(("filter", self.name, kwargs))
            return self

        @property
        def last(self):
            return self

        async def count(self):
            return 1

        async def is_visible(self):
            return True

        async def wait_for(self, **kwargs):
            raise AssertionError("matching configuration must not reopen")

        async def click(self, **kwargs):
            raise AssertionError("matching configuration must not toggle")

    class Page:
        def locator(self, selector):
            events.append(("locator", selector))
            return Locator(selector)

    asyncio.run(_configure_ai_video(Page(), ratio="9:16", duration=8))

    assert events[0] == ("locator", "button")


def test_video_configuration_reports_missing_slider_as_composer_stage():
    class Locator:
        def __init__(self, *, matching=False):
            self.matching = matching

        def filter(self, **kwargs):
            return self

        @property
        def last(self):
            return self

        async def count(self):
            return 0 if self.matching else 1

        async def is_visible(self):
            return False

        async def wait_for(self, **kwargs):
            if kwargs.get("timeout") == 10_000:
                raise TimeoutError("slider missing")

        async def click(self, **kwargs):
            return None

    class Page:
        def __init__(self):
            self.calls = 0

        def locator(self, selector):
            self.calls += 1
            return Locator(matching=self.calls == 1)

        def get_by_role(self, role):
            assert role == "slider"
            return Locator()

    with pytest.raises(RuntimeError, match="stage=configuration_controls"):
        asyncio.run(_configure_ai_video(Page(), ratio="9:16", duration=8))


def test_legacy_video_command_is_removed_from_browser_editor_content():
    value = _video_prompt_for_ui(
        "生成视频： 生成视频: Generate video: 生成@image2介绍@image1的视频，中文。",
        ratio="9:16",
        duration=10,
        reference_count=2,
    )
    assert value == "生成@image2介绍@image1的视频，中文。"
    assert len(value) <= 500


def test_video_prompt_rejects_content_beyond_doubao_500_character_limit():
    with pytest.raises(ValueError, match="500-character"):
        _video_prompt_for_ui(
            "x" * 501,
            ratio="9:16",
            duration=10,
            reference_count=0,
        )


def test_video_prompt_accepts_500_creative_characters_without_transport_prefix():
    value = _video_prompt_for_ui(
        "x" * 500,
        ratio="9:16",
        duration=10,
        reference_count=2,
    )
    assert len(value) == 500
    assert not value.startswith("生成视频：")


def test_video_prompt_flattens_structured_packet_for_single_paragraph_editor():
    value = _video_prompt_for_ui(
        "Reference bindings: @image1=character\n"
        "Motion and effects: shards multiply\n"
        "Dialogue: 'Phone down.'",
        ratio="9:16",
        duration=9,
        reference_count=1,
    )

    assert value == (
        "Reference bindings: @image1=character "
        "Motion and effects: shards multiply Dialogue: 'Phone down.'"
    )
    assert "\n" not in value


def test_numeric_chat_message_cannot_impersonate_ai_creation_composer():
    class Locator:
        async def count(self):
            return 1

        def nth(self, _index):
            return self

        async def is_visible(self):
            return True

    class Page:
        url = "https://www.doubao.com/chat/38436268582100226"

        def get_by_text(self, *_args, **_kwargs):
            return Locator()

    assert asyncio.run(context_generate._video_composer_ready(Page())) is False


def test_ai_creation_navigation_never_uses_ordinary_chat_video_action():
    source = inspect.getsource(context_generate._navigate_ai_creation)

    assert "_click_bottom_video_mode" not in source


def test_managed_doubao_page_reuses_profile_tab_before_creating_one():
    existing = type("Page", (), {"url": "https://www.doubao.com/chat/"})()

    class Context:
        pages = [type("Page", (), {"url": "about:blank"})(), existing]

        async def new_page(self):
            raise AssertionError("must not create a second Profile tab")

    page, owns_page = asyncio.run(_managed_doubao_page(Context()))

    assert page is existing
    assert owns_page is False


def test_video_editor_geometry_rejects_sidebar_and_accepts_responsive_composer():
    assert _video_editor_geometry_score(
        box={"x": 20, "y": 28, "width": 240, "height": 36},
        viewport_height=1200,
    ) == -1
    assert _video_editor_geometry_score(
        box={"x": 520, "y": 1010, "width": 1030, "height": 96},
        viewport_height=1200,
    ) > 0
    assert _video_editor_geometry_score(
        box={"x": 696, "y": 199, "width": 808, "height": 24},
        viewport_height=1200,
    ) > 0


def test_editor_text_reads_textarea_value_instead_of_empty_inner_text():
    class Textarea:
        async def evaluate(self, _script):
            return "TEXTAREA"

        async def input_value(self):
            return "committed prompt"

        async def inner_text(self):
            raise AssertionError("textarea must be read through input_value")

    assert asyncio.run(_editor_text(Textarea())) == "committed prompt"


def test_ai_creation_controls_set_duration_before_ratio():
    events = []

    class Locator:
        def __init__(self, name):
            self.name = name

        def filter(self, **kwargs):
            events.append(("filter", self.name, kwargs))
            return self

        @property
        def last(self):
            return self

        async def wait_for(self, **kwargs):
            events.append(("wait", self.name))

        async def click(self, **kwargs):
            events.append(("click", self.name))

    class Keyboard:
        async def press(self, key):
            events.append(("key", key))

    class Page:
        keyboard = Keyboard()

        def locator(self, selector):
            return Locator(f"locator:{selector}")

        def get_by_role(self, role, **kwargs):
            return Locator(f"role:{role}:{kwargs.get('name', '')}")

        async def wait_for_timeout(self, value):
            events.append(("sleep", value))

    asyncio.run(_configure_ai_video(Page(), ratio="9:16", duration=6))

    slider_click = events.index(("click", "role:slider:"))
    home = events.index(("key", "Home"))
    ratio_click = events.index(("click", "role:button:9:16"))
    assert slider_click < home < ratio_click
    assert events.count(("key", "ArrowRight")) == 2


def test_probe_uses_managed_video_composer_without_submitting(monkeypatch):
    events = []

    class Client:
        def __init__(self, **kwargs):
            self.proxy_url = kwargs.get("proxy_url")

        async def __aenter__(self):
            events.append("client_enter")
            return self

        async def __aexit__(self, *_args):
            events.append("client_exit")

    async def probe(*, browser_cdp_url):
        events.append(("probe", browser_cdp_url))
        return {"status": "capable", "model": "seedance_v2.0_mini"}

    monkeypatch.setattr(context_generate, "DoubaoChatClient", Client)
    monkeypatch.setattr(context_generate, "_probe_video_in_browser", probe)

    result = asyncio.run(
        context_generate._run(
            {
                "action": "probe",
                "cookies": [{"name": "sessionid", "value": "redacted"}],
                "browser_cdp_url": "http://127.0.0.1:19239",
            }
        )
    )

    assert result["status"] == "capable"
    assert events == [
        "client_enter",
        ("probe", "http://127.0.0.1:19239"),
        "client_exit",
    ]


def test_manual_verification_prepares_seedance_challenge(monkeypatch):
    events = []

    class Client:
        def __init__(self, **kwargs):
            self.proxy_url = kwargs.get("proxy_url")

        async def __aenter__(self):
            events.append("client_enter")
            return self

        async def __aexit__(self, *_args):
            events.append("client_exit")

    async def challenge(*, browser_cdp_url, prompt, ratio, duration):
        events.append(("challenge", browser_cdp_url, prompt, ratio, duration))
        return {"status": "ready_to_submit"}

    monkeypatch.setattr(context_generate, "DoubaoChatClient", Client)
    monkeypatch.setattr(context_generate, "_prepare_manual_video_challenge", challenge)

    result = asyncio.run(
        context_generate._run(
            {
                "action": "manual_video_challenge",
                "cookies": [{"name": "sessionid", "value": "redacted"}],
                "browser_cdp_url": "http://127.0.0.1:19239",
                "prompt": "请简短回复：验证完成。",
                "ratio": "9:16",
                "duration": 4,
            }
        )
    )

    assert result["status"] == "ready_to_submit"
    assert events == [
        "client_enter",
        (
            "challenge",
            "http://127.0.0.1:19239",
            "请简短回复：验证完成。",
            "9:16",
            4,
        ),
        "client_exit",
    ]


def test_manual_challenge_opens_seedance_without_uploading_media():
    source = inspect.getsource(context_generate._prepare_manual_video_challenge)

    assert "_open_ai_video_composer" in source
    assert "_configure_ai_video" in source
    assert "set_input_files" not in source


def test_auth_probe_requires_explicit_account_success_and_identifier():
    assert context_generate._classify_account_info(
        status=200,
        url="https://www.doubao.com/passport/account/info/v2/?aid=497858",
        body=b'{"message":"success","data":{"user_id":"123"}}',
    ) == {"status": "authenticated"}
    assert context_generate._classify_account_info(
        status=200,
        url="https://www.doubao.com/passport/account/info/v2/?aid=497858",
        body=b'{"message":"error","data":{"error_code":13,"user_id":"0"}}',
    ) == {"status": "auth_required"}


def test_auth_probe_fails_closed_for_ambiguous_account_response():
    result = context_generate._classify_account_info(
        status=200,
        url="https://www.doubao.com/passport/account/info/v2/?aid=497858",
        body=b'{"message":"success","data":{}}',
    )
    assert result["status"] == "failed"
    assert result["error_code"] == "doubao_auth_probe_inconclusive"


def test_real_page_video_request_is_validated_without_rebuilding_envelope():
    payload = {
        "client_meta": {"signed_page_state": "keep"},
        "chat_ability": {
            "ability_type": 17,
            "ability_param": json.dumps(
                {
                    "model": "seedance_v2.0_mini",
                    "ratio": "9:16",
                    "duration": 4,
                    "ab": "keep",
                }
            ),
        },
    }

    result = _validate_page_video_request(payload, ratio="9:16", duration=4)
    params = json.loads(result["chat_ability"]["ability_param"])

    assert result["client_meta"] == {"signed_page_state": "keep"}
    assert params == {
        "model": "seedance_v2.0_mini",
        "ratio": "9:16",
        "duration": 4,
        "ab": "keep",
    }


def test_real_page_video_request_is_observed_without_network_interception():
    source = inspect.getsource(context_generate._submit_video_in_browser)

    assert 'page.on("request", observe_video_contract)' in source
    assert 'page.route("**/chat/completion**"' not in source
    assert 'route.continue_()' not in source
    assert 'route.abort(' not in source


def test_reference_upload_reasserts_video_mode_and_parameters_before_prompt():
    source = inspect.getsource(context_generate._submit_video_in_browser)
    upload = source.index("await file_input.set_input_files")
    reopen = source.index("await _open_ai_video_composer(page)", upload)
    reconfigure = source.index("await _configure_ai_video(page", reopen)
    prompt = source.index("visible_prompt = _video_prompt_for_ui", reconfigure)

    assert upload < reopen < reconfigure < prompt


def test_numeric_chat_url_is_a_durable_post_submit_acknowledgement():
    assert context_generate._conversation_id_from_page_url(
        "https://www.doubao.com/chat/38436222074597378"
    ) == "38436222074597378"


@pytest.mark.parametrize(
    "url",
    [
        "https://www.doubao.com/chat/create-image",
        "https://www.doubao.com/chat/local_12345678",
        "https://www.doubao.com/security/doubao-region-ban",
        "https://example.com/chat/38436222074597378",
    ],
)
def test_non_durable_page_url_is_not_accepted_as_remote_task(url):
    assert context_generate._conversation_id_from_page_url(url) == ""


def test_page_url_recovery_returns_pending_result_without_resubmission():
    page = type(
        "Page",
        (),
        {"url": "https://www.doubao.com/chat/38436222074597378"},
    )()

    result = context_generate._page_owned_pending_result(page, prompt="hook")

    assert result is not None
    assert result.conversation_id == "38436222074597378"
    assert result.videos == []


def test_non_video_page_request_is_rejected_fail_closed():
    with pytest.raises(ValueError, match="video generation mode"):
        _validate_page_video_request(
            {"chat_ability": {"ability_type": 0, "ability_param": "{}"}},
            ratio="9:16",
            duration=4,
        )


def test_video_contract_does_not_depend_on_dom_prompt_serialization():
    payload = {
        "messages": [{"content_block": [{"content": '{"text":"normalized by page"}'}]}],
        "chat_ability": {
            "ability_type": 17,
            "ability_param": json.dumps(
                {"model": "seedance_v2.0_mini", "ratio": "9:16", "duration": 4}
            ),
        },
    }

    assert _payload_contains_text(payload, "original DOM prompt") is False
    result = _validate_page_video_request(payload, ratio="9:16", duration=4)
    assert json.loads(result["chat_ability"]["ability_param"]) == {
        "model": "seedance_v2.0_mini",
        "ratio": "9:16",
        "duration": 4,
    }


def test_submission_contract_evidence_proves_ai_creation_without_private_payload():
    payload = {
        "messages": [{"content": "private user prompt"}],
        "chat_ability": {
            "ability_type": 17,
            "ability_param": json.dumps(
                {"model": "seedance_v2.0_mini", "ratio": "9:16", "duration": 6}
            ),
        },
        "signature": "private signed request",
    }

    evidence = context_generate._submission_contract_evidence(
        payload, ratio="9:16", duration=6, reference_count=2
    )

    assert evidence == {
        "surface": "ai_creation",
        "ability_type": 17,
        "model": "seedance_v2.0_mini",
        "ratio": "9:16",
        "duration": 6,
        "reference_count": 2,
    }
    serialized = json.dumps(evidence)
    assert "private user prompt" not in serialized
    assert "private signed request" not in serialized


def test_page_video_request_mismatch_is_rejected_without_rewrite():
    payload = {
        "chat_ability": {
            "ability_type": 17,
            "ability_param": json.dumps(
                {"model": "seedance_v2.0_mini", "ratio": "1:1", "duration": 10}
            ),
        },
    }

    with pytest.raises(ValueError, match="requested contract"):
        _validate_page_video_request(payload, ratio="9:16", duration=4)


def test_page_request_matching_finds_only_the_current_visible_prompt():
    payload = {
        "messages": [{"content_block": [{"content": '{"text":"current prompt"}'}]}]
    }

    assert _payload_contains_text(payload, "current prompt") is True
    assert _payload_contains_text(payload, "different prompt") is False


def test_region_restriction_is_a_stable_pool_signal():
    error = RuntimeError("private upstream detail")
    error.code = "doubao_region_restricted"
    error.public_message = "当前豆包账号的固定网络出口不支持视频生成。"

    assert _failure_result(error) == {
        "status": "failed",
        "error": "当前豆包账号的固定网络出口不支持视频生成。",
        "error_code": "doubao_region_restricted",
    }


def test_unconfirmed_submit_preserves_non_rotating_stable_code():
    error = RuntimeError("private transport detail")
    error.code = "doubao_submit_unconfirmed"
    error.public_message = "豆包未返回可确认的任务编号。"

    assert _failure_result(error) == {
        "status": "failed",
        "error": "豆包未返回可确认的任务编号。",
        "error_code": "doubao_submit_unconfirmed",
    }
