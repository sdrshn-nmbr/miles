"""Unit tests for SessionRegistryV2 and LinearTrajectory.

Tests the session registry CRUD and the trajectory pretokenized state management
logic in isolation (no HTTP server, no real tokenizer).
"""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from miles.rollout.session.errors import MessageValidationError, SessionNotFoundError, TokenizationError
from miles.rollout.session.types import SessionRecord
from miles.rollout.session.v2.session_state import (
    SessionRegistryV2,
    SessionStateV2,
    commit_generation,
    position_for_request,
    prepare_pretokenized,
)
from miles.utils.chat_template_utils.tito_tokenizer import FixedTemplate, TITOTokenizer

_MOCK_FIRST_TURN_TOKENS = [0]


class _MockTITOTokenizer(TITOTokenizer):
    """Stub for unit tests: returns pretokenized_token_ids unchanged (no
    incremental tokens), renders first-turn prompts as a fixed sentinel, and
    skips real tokenizer operations.
    """

    def create_comparator(self):
        return None

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        add_generation_prompt: bool,
        tools: list[dict[str, Any]] | None = None,
        tokenize: bool = False,
    ) -> list[int]:
        return list(_MOCK_FIRST_TURN_TOKENS)

    def tokenize_additional_messages(
        self,
        old_messages: list[dict[str, Any]],
        new_messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> list[int]:
        return []

    def merge_tokens(
        self,
        old_messages: list[dict[str, Any]],
        new_messages: list[dict[str, Any]],
        pretokenized_token_ids: list[int],
        tools: list[dict[str, Any]] | None = None,
    ) -> list[int]:
        return list(pretokenized_token_ids)


def _make_mock_tito(tito_cls, allowed_append_roles: list[str]) -> TITOTokenizer:
    configured_tito_cls = type(
        f"_Configured{tito_cls.__name__}",
        (tito_cls,),
        {"FIXED_TEMPLATE": FixedTemplate(allowed_append_roles=frozenset(allowed_append_roles))},
    )
    return configured_tito_cls(tokenizer=None, assistant_start_str="<|im_start|>assistant")


def _make_registry(allowed_append_roles: list[str]) -> SessionRegistryV2:
    args = SimpleNamespace()
    mock_tito = _make_mock_tito(_MockTITOTokenizer, allowed_append_roles)
    return SessionRegistryV2(args, tokenizer=None, tito_tokenizer=mock_tito)


def _commit(
    state: SessionStateV2, request_messages, assistant_message, prompt_ids, completion_ids, *, max_trim_tokens=0
):
    """Drive one committed generation through the serving surface (record stub)."""
    record = SessionRecord(
        timestamp=float(len(state.tree.nodes)),
        method="POST",
        path="/v1/chat/completions",
        status_code=200,
        request={"messages": list(request_messages)},
        response={},
    )
    return commit_generation(
        state,
        parent=state.active_leaf,
        request_messages=request_messages,
        assistant_message=assistant_message,
        prompt_token_ids=prompt_ids,
        completion_token_ids=completion_ids,
        max_trim_tokens=max_trim_tokens,
        record=record,
        response_id=f"resp-{len(state.tree.nodes)}",
        finish_reason="stop",
    )


@pytest.fixture
def registry():
    """Tool-only registry (explicit: the ctor default is tool+user)."""
    return _make_registry(allowed_append_roles=["tool"])


@pytest.fixture
def registry_with_system():
    """Registry that allows both tool and system in appended messages."""
    return _make_registry(allowed_append_roles=["tool", "system"])


@pytest.fixture
def registry_with_user():
    """Registry that allows tool and user in appended messages."""
    return _make_registry(allowed_append_roles=["tool", "user"])


class TestSessionCRUD:
    def test_create_session(self, registry: SessionRegistryV2):
        session_id = registry.create_session()
        assert session_id is not None
        assert len(session_id) == 32
        assert session_id in registry.sessions

    def test_get_session(self, registry: SessionRegistryV2):
        session_id = registry.create_session()
        session = registry.get_session(session_id)
        assert session.active_records() == []

    def test_get_session_not_found(self, registry: SessionRegistryV2):
        with pytest.raises(SessionNotFoundError):
            registry.get_session("nonexistent")

    def test_remove_session(self, registry: SessionRegistryV2):
        session_id = registry.create_session()
        registry.remove_session(session_id)  # no raise = success
        assert session_id not in registry.sessions
        with pytest.raises(SessionNotFoundError):
            registry.remove_session(session_id)

    def test_committed_generation_carries_its_record(self, registry: SessionRegistryV2):
        session_id = registry.create_session()
        session = registry.get_session(session_id)
        node = _commit(session, [{"role": "user", "content": "hello"}], ASSISTANT_MSG_1, [1, 2], [10])

        assert len(session.active_records()) == 1
        assert session.active_records()[0] is node.record
        assert session.active_records()[0].path == "/v1/chat/completions"

    def test_append_record_missing_session(self, registry: SessionRegistryV2):
        with pytest.raises(SessionNotFoundError):
            registry.get_session("missing")


# ---------------------------------------------------------------------------
# Messages for multi-turn pretokenized tests
# ---------------------------------------------------------------------------

SYS_MSG = {"role": "system", "content": "You are a helpful assistant."}
USER_MSG = {"role": "user", "content": "What's the weather in Beijing?"}
ASSISTANT_MSG_1 = {
    "role": "assistant",
    "content": None,
    "tool_calls": [
        {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Beijing"}'}}
    ],
}
TOOL_MSG_1 = {"role": "tool", "content": '{"temperature": 25}', "tool_call_id": "call_1"}
ASSISTANT_MSG_2 = {
    "role": "assistant",
    "content": "It's 25\u00b0C in Beijing. Let me also check Shanghai.",
    "tool_calls": [
        {"id": "call_2", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Shanghai"}'}}
    ],
}
TOOL_MSG_2 = {"role": "tool", "content": '{"temperature": 30}', "tool_call_id": "call_2"}
ASSISTANT_MSG_FINAL = {"role": "assistant", "content": "Beijing is 25\u00b0C and Shanghai is 30\u00b0C."}
RETRY_SYS_MSG = {"role": "system", "content": "Please try using the tools to answer."}


class TestSingleUserTurnPretokenized:
    """Test prepare_pretokenized and update_pretokenized_state across turns."""

    def test_first_turn_renders_from_scratch(self, registry: SessionRegistryV2):
        """First turn has no prior token_ids, so prepare renders from scratch."""
        sid = registry.create_session()
        session = registry.get_session(sid)
        messages = [SYS_MSG, USER_MSG]
        result = prepare_pretokenized(session, messages, tools=None, tito_tokenizer=registry.tito_tokenizer)
        assert result == _MOCK_FIRST_TURN_TOKENS

    def test_two_turn_trajectory(self, registry: SessionRegistryV2):
        """Full 2-turn: user -> assistant(tool_call) -> tool -> final answer."""
        sid = registry.create_session()
        session = registry.get_session(sid)

        # --- Turn 1: [sys, user] -> assistant with tool_call ---
        turn1_messages = [SYS_MSG, USER_MSG]
        assert (
            prepare_pretokenized(session, turn1_messages, tools=None, tito_tokenizer=registry.tito_tokenizer)
            == _MOCK_FIRST_TURN_TOKENS
        )

        turn1_prompt_ids = [1, 2, 3, 4, 5]
        turn1_completion_ids = [10, 11, 12]
        _commit(session, turn1_messages, ASSISTANT_MSG_1, turn1_prompt_ids, turn1_completion_ids, max_trim_tokens=0)

        assert session.active_messages() == [SYS_MSG, USER_MSG, ASSISTANT_MSG_1]
        assert session.active_token_ids() == [1, 2, 3, 4, 5, 10, 11, 12]

        # --- Turn 2: [sys, user, assistant, tool] -> final answer ---
        turn2_messages = [SYS_MSG, USER_MSG, ASSISTANT_MSG_1, TOOL_MSG_1]
        result = prepare_pretokenized(session, turn2_messages, tools=None, tito_tokenizer=registry.tito_tokenizer)
        assert result == [1, 2, 3, 4, 5, 10, 11, 12]

        turn2_prompt_ids = [1, 2, 3, 4, 5, 10, 11, 12, 20, 21]
        turn2_completion_ids = [30, 31, 32]
        _commit(
            session, turn2_messages, ASSISTANT_MSG_FINAL, turn2_prompt_ids, turn2_completion_ids, max_trim_tokens=0
        )

        assert session.active_messages() == [SYS_MSG, USER_MSG, ASSISTANT_MSG_1, TOOL_MSG_1, ASSISTANT_MSG_FINAL]
        assert session.active_token_ids() == [1, 2, 3, 4, 5, 10, 11, 12, 20, 21, 30, 31, 32]

    def test_three_turn_trajectory(self, registry: SessionRegistryV2):
        """Full 3-turn: user -> ass(tool) -> tool -> ass(tool) -> tool -> final."""
        sid = registry.create_session()
        session = registry.get_session(sid)

        # Turn 1
        t1_msgs = [SYS_MSG, USER_MSG]
        _commit(session, t1_msgs, ASSISTANT_MSG_1, [1, 2, 3], [10, 11], max_trim_tokens=0)

        # Turn 2
        t2_msgs = [SYS_MSG, USER_MSG, ASSISTANT_MSG_1, TOOL_MSG_1]
        result = prepare_pretokenized(session, t2_msgs, tools=None, tito_tokenizer=registry.tito_tokenizer)
        assert result == [1, 2, 3, 10, 11]

        _commit(session, t2_msgs, ASSISTANT_MSG_2, [1, 2, 3, 10, 11, 20, 21], [30, 31], max_trim_tokens=0)

        # Turn 3
        t3_msgs = [SYS_MSG, USER_MSG, ASSISTANT_MSG_1, TOOL_MSG_1, ASSISTANT_MSG_2, TOOL_MSG_2]
        result = prepare_pretokenized(session, t3_msgs, tools=None, tito_tokenizer=registry.tito_tokenizer)
        assert result == [1, 2, 3, 10, 11, 20, 21, 30, 31]

        _commit(
            session, t3_msgs, ASSISTANT_MSG_FINAL, [1, 2, 3, 10, 11, 20, 21, 30, 31, 40], [50, 51], max_trim_tokens=0
        )

        assert len(session.active_messages()) == 7  # sys, user, ass1, tool1, ass2, tool2, final
        assert session.active_token_ids() == [1, 2, 3, 10, 11, 20, 21, 30, 31, 40, 50, 51]

    def test_prefix_mismatch_raises(self, registry: SessionRegistryV2):
        """update_pretokenized_state asserts stored token_ids is prefix of new."""
        sid = registry.create_session()
        session = registry.get_session(sid)
        _commit(session, [SYS_MSG, USER_MSG], ASSISTANT_MSG_1, [1, 2, 3], [10, 11], max_trim_tokens=0)

        with pytest.raises(TokenizationError, match="pretokenized prefix mismatch"):
            _commit(
                session,
                [SYS_MSG, USER_MSG, ASSISTANT_MSG_1, TOOL_MSG_1],
                ASSISTANT_MSG_FINAL,
                [9, 9, 9, 20, 21],  # does NOT start with [1,2,3,10,11]
                [30],
                max_trim_tokens=0,
            )

    def test_disallowed_env_role_in_suffix_raises(self, registry: SessionRegistryV2):
        """The append-role gate still guards env roles (assistants are exempt:
        they are prompt material for compaction branches)."""
        sid = registry.create_session()
        session = registry.get_session(sid)
        _commit(session, [SYS_MSG, USER_MSG], ASSISTANT_MSG_1, [1, 2, 3], [10], max_trim_tokens=0)

        bad_messages = [SYS_MSG, USER_MSG, ASSISTANT_MSG_1, {"role": "user", "content": "not allowed here"}]
        position_for_request(session, bad_messages)
        with pytest.raises(MessageValidationError, match="role=.user.*allowed="):
            prepare_pretokenized(session, bad_messages, tools=None, tito_tokenizer=registry.tito_tokenizer)

    def test_session_not_found_raises(self, registry: SessionRegistryV2):
        with pytest.raises(SessionNotFoundError, match="session not found"):
            registry.get_session("nonexistent")

    def test_no_system_message(self, registry: SessionRegistryV2):
        """Works without system message (system is optional)."""
        sid = registry.create_session()
        session = registry.get_session(sid)
        msgs = [USER_MSG]
        _commit(session, msgs, ASSISTANT_MSG_1, [1, 2], [10], max_trim_tokens=0)

        t2_msgs = [USER_MSG, ASSISTANT_MSG_1, TOOL_MSG_1]
        result = prepare_pretokenized(session, t2_msgs, tools=None, tito_tokenizer=registry.tito_tokenizer)
        assert result == [1, 2, 10]

    def test_multiple_system_messages_at_start(self, registry: SessionRegistryV2):
        """Multiple system messages before the user message are allowed (part of stored prefix)."""
        sid = registry.create_session()
        session = registry.get_session(sid)
        extra_sys = {"role": "system", "content": "Extra instructions."}
        msgs = [SYS_MSG, extra_sys, USER_MSG]
        result = prepare_pretokenized(session, msgs, tools=None, tito_tokenizer=registry.tito_tokenizer)
        assert result == _MOCK_FIRST_TURN_TOKENS  # first turn, no prior tokens

        _commit(session, msgs, ASSISTANT_MSG_1, [1, 2, 3, 4], [10, 11], max_trim_tokens=0)
        assert session.active_messages() == [SYS_MSG, extra_sys, USER_MSG, ASSISTANT_MSG_1]

        t2_msgs = [SYS_MSG, extra_sys, USER_MSG, ASSISTANT_MSG_1, TOOL_MSG_1]
        result = prepare_pretokenized(session, t2_msgs, tools=None, tito_tokenizer=registry.tito_tokenizer)
        assert result == [1, 2, 3, 4, 10, 11]


# ---------------------------------------------------------------------------
# TestAppendRole* — allowed_append_roles policy tests
#
# Each class tests one configuration: tool-only, tool+system, tool+user
# (the ctor default).  Tests verify which appended roles are accepted or
# rejected under each allowed_append_roles setting.
# ---------------------------------------------------------------------------


class TestAppendRoleToolOnly:
    """Config: allowed_append_roles=['tool']."""

    def test_tool_append_allowed(self, registry: SessionRegistryV2):
        sid = registry.create_session()
        session = registry.get_session(sid)
        _commit(session, [SYS_MSG, USER_MSG], ASSISTANT_MSG_1, [1, 2, 3], [10], max_trim_tokens=0)

        messages = [SYS_MSG, USER_MSG, ASSISTANT_MSG_1, TOOL_MSG_1]
        result = prepare_pretokenized(session, messages, tools=None, tito_tokenizer=registry.tito_tokenizer)
        assert isinstance(result, list)

    def test_system_append_rejected(self, registry: SessionRegistryV2):
        sid = registry.create_session()
        session = registry.get_session(sid)
        _commit(session, [SYS_MSG, USER_MSG], ASSISTANT_MSG_1, [1, 2, 3], [10, 11], max_trim_tokens=0)

        messages = [SYS_MSG, USER_MSG, ASSISTANT_MSG_1, TOOL_MSG_1, RETRY_SYS_MSG]
        with pytest.raises(MessageValidationError, match="role='system'.*allowed="):
            prepare_pretokenized(session, messages, tools=None, tito_tokenizer=registry.tito_tokenizer)

    def test_user_append_rejected(self, registry: SessionRegistryV2):
        sid = registry.create_session()
        session = registry.get_session(sid)
        _commit(session, [SYS_MSG, USER_MSG], ASSISTANT_MSG_1, [1, 2, 3], [10], max_trim_tokens=0)

        messages = [SYS_MSG, USER_MSG, ASSISTANT_MSG_1, TOOL_MSG_1, {"role": "user", "content": "extra"}]
        with pytest.raises(MessageValidationError, match="role='user'.*allowed="):
            prepare_pretokenized(session, messages, tools=None, tito_tokenizer=registry.tito_tokenizer)


class TestAppendRoleToolSystem:
    """Config: allowed_append_roles=['tool', 'system']."""

    def test_tool_append_allowed(self, registry_with_system: SessionRegistryV2):
        sid = registry_with_system.create_session()
        session = registry_with_system.get_session(sid)
        _commit(session, [SYS_MSG, USER_MSG], ASSISTANT_MSG_1, [1, 2, 3], [10], max_trim_tokens=0)

        messages = [SYS_MSG, USER_MSG, ASSISTANT_MSG_1, TOOL_MSG_1]
        result = prepare_pretokenized(
            session, messages, tools=None, tito_tokenizer=registry_with_system.tito_tokenizer
        )
        assert isinstance(result, list)

    def test_system_append_allowed(self, registry_with_system: SessionRegistryV2):
        sid = registry_with_system.create_session()
        session = registry_with_system.get_session(sid)
        _commit(session, [SYS_MSG, USER_MSG], ASSISTANT_MSG_1, [1, 2, 3], [10, 11], max_trim_tokens=0)

        messages = [SYS_MSG, USER_MSG, ASSISTANT_MSG_1, TOOL_MSG_1, RETRY_SYS_MSG]
        result = prepare_pretokenized(
            session, messages, tools=None, tito_tokenizer=registry_with_system.tito_tokenizer
        )
        assert result == [1, 2, 3, 10, 11]

    def test_system_then_assistant_trajectory(self, registry_with_system: SessionRegistryV2):
        """Full trajectory with a retry system message between tool-call turns."""
        sid = registry_with_system.create_session()
        session = registry_with_system.get_session(sid)

        t1_msgs = [SYS_MSG, USER_MSG]
        _commit(session, t1_msgs, ASSISTANT_MSG_1, [1, 2, 3], [10, 11], max_trim_tokens=0)

        t2_msgs = [SYS_MSG, USER_MSG, ASSISTANT_MSG_1, TOOL_MSG_1, RETRY_SYS_MSG]
        result = prepare_pretokenized(session, t2_msgs, tools=None, tito_tokenizer=registry_with_system.tito_tokenizer)
        assert isinstance(result, list)

        _commit(session, t2_msgs, ASSISTANT_MSG_2, [1, 2, 3, 10, 11, 20, 21, 22], [30, 31], max_trim_tokens=0)
        assert session.active_messages() == [
            SYS_MSG,
            USER_MSG,
            ASSISTANT_MSG_1,
            TOOL_MSG_1,
            RETRY_SYS_MSG,
            ASSISTANT_MSG_2,
        ]

        t3_msgs = [SYS_MSG, USER_MSG, ASSISTANT_MSG_1, TOOL_MSG_1, RETRY_SYS_MSG, ASSISTANT_MSG_2, TOOL_MSG_2]
        result = prepare_pretokenized(session, t3_msgs, tools=None, tito_tokenizer=registry_with_system.tito_tokenizer)
        assert isinstance(result, list)

    def test_user_append_rejected(self, registry_with_system: SessionRegistryV2):
        sid = registry_with_system.create_session()
        session = registry_with_system.get_session(sid)
        _commit(session, [SYS_MSG, USER_MSG], ASSISTANT_MSG_1, [1, 2, 3], [10], max_trim_tokens=0)

        messages = [SYS_MSG, USER_MSG, ASSISTANT_MSG_1, TOOL_MSG_1, {"role": "user", "content": "extra"}]
        with pytest.raises(MessageValidationError, match="role='user'.*allowed="):
            prepare_pretokenized(session, messages, tools=None, tito_tokenizer=registry_with_system.tito_tokenizer)


class TestAppendRoleToolUser:
    """Config: allowed_append_roles=['tool', 'user']; user follow-ups are allowed here."""

    def test_tool_append_allowed(self, registry_with_user: SessionRegistryV2):
        sid = registry_with_user.create_session()
        session = registry_with_user.get_session(sid)
        _commit(session, [SYS_MSG, USER_MSG], ASSISTANT_MSG_1, [1, 2, 3], [10], max_trim_tokens=0)

        messages = [SYS_MSG, USER_MSG, ASSISTANT_MSG_1, TOOL_MSG_1]
        result = prepare_pretokenized(session, messages, tools=None, tito_tokenizer=registry_with_user.tito_tokenizer)
        assert isinstance(result, list)

    def test_user_append_allowed(self, registry_with_user: SessionRegistryV2):
        sid = registry_with_user.create_session()
        session = registry_with_user.get_session(sid)
        _commit(session, [SYS_MSG, USER_MSG], ASSISTANT_MSG_1, [1, 2, 3], [10], max_trim_tokens=0)

        messages = [SYS_MSG, USER_MSG, ASSISTANT_MSG_1, TOOL_MSG_1, {"role": "user", "content": "follow-up"}]
        result = prepare_pretokenized(session, messages, tools=None, tito_tokenizer=registry_with_user.tito_tokenizer)
        assert isinstance(result, list)

    def test_user_then_assistant_trajectory(self, registry_with_user: SessionRegistryV2):
        """Full trajectory: tool → user follow-up → assistant → tool → final."""
        sid = registry_with_user.create_session()
        session = registry_with_user.get_session(sid)

        # Turn 1: [sys, user] -> assistant(tool_call)
        t1_msgs = [SYS_MSG, USER_MSG]
        _commit(session, t1_msgs, ASSISTANT_MSG_1, [1, 2, 3], [10, 11], max_trim_tokens=0)

        # Turn 2: append tool + user follow-up -> assistant(tool_call)
        follow_up = {"role": "user", "content": "Also check Shanghai."}
        t2_msgs = [SYS_MSG, USER_MSG, ASSISTANT_MSG_1, TOOL_MSG_1, follow_up]
        result = prepare_pretokenized(session, t2_msgs, tools=None, tito_tokenizer=registry_with_user.tito_tokenizer)
        assert isinstance(result, list)

        _commit(session, t2_msgs, ASSISTANT_MSG_2, [1, 2, 3, 10, 11, 20, 21, 22], [30, 31], max_trim_tokens=0)
        assert session.active_messages() == [
            SYS_MSG,
            USER_MSG,
            ASSISTANT_MSG_1,
            TOOL_MSG_1,
            follow_up,
            ASSISTANT_MSG_2,
        ]

        # Turn 3: append tool after the second assistant
        t3_msgs = [SYS_MSG, USER_MSG, ASSISTANT_MSG_1, TOOL_MSG_1, follow_up, ASSISTANT_MSG_2, TOOL_MSG_2]
        result = prepare_pretokenized(session, t3_msgs, tools=None, tito_tokenizer=registry_with_user.tito_tokenizer)
        assert isinstance(result, list)

    def test_system_append_rejected(self, registry_with_user: SessionRegistryV2):
        sid = registry_with_user.create_session()
        session = registry_with_user.get_session(sid)
        _commit(session, [SYS_MSG, USER_MSG], ASSISTANT_MSG_1, [1, 2, 3], [10, 11], max_trim_tokens=0)

        messages = [SYS_MSG, USER_MSG, ASSISTANT_MSG_1, TOOL_MSG_1, RETRY_SYS_MSG]
        with pytest.raises(MessageValidationError, match="role='system'.*allowed="):
            prepare_pretokenized(session, messages, tools=None, tito_tokenizer=registry_with_user.tito_tokenizer)


class TestCarriedAssistant:
    """Client-carried assistants in a branch suffix are prompt material and
    inherit the attach node's snapshot like any other suffix."""

    def test_carried_assistant_before_user_allowed(self):
        mock_tito = _make_mock_tito(_MockTITOTokenizer, ["tool", "user"])
        registry = SessionRegistryV2(SimpleNamespace(), tokenizer=None, tito_tokenizer=mock_tito)
        sid = registry.create_session()
        session = registry.get_session(sid)
        _commit(session, [SYS_MSG, USER_MSG], ASSISTANT_MSG_1, [1, 2, 3], [10], max_trim_tokens=0)

        carried = {"role": "assistant", "content": "carried summary"}
        messages = [SYS_MSG, USER_MSG, ASSISTANT_MSG_1, TOOL_MSG_1, carried, {"role": "user", "content": "next"}]
        result = prepare_pretokenized(session, messages, tools=None, tito_tokenizer=registry.tito_tokenizer)
        # The mock merge returns the pretokenized prefix unchanged: getting the
        # snapshot back proves the merge path ran (a from-scratch render would
        # return the first-turn sentinel) and the view stayed on the parent.
        assert result == [1, 2, 3, 10]
        assert session.active_leaf is session.tree.nodes[0]


