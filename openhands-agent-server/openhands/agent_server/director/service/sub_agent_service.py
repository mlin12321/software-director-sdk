"""The agents that agents of an org start with the `task` tool."""

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from uuid import UUID

from openhands.sdk.conversation.impl.local_conversation import LocalConversation
from openhands.sdk.conversation.state import ConversationExecutionStatus
from openhands.sdk.event import ActionEvent, Event
from openhands.sdk.logger import get_logger


logger = get_logger(__name__)

NOT_CHECKED = "This action could not be checked, so it was not run."


@dataclass
class SubAgentService:
    """Holds each agent an agent of an org starts as that agent.

    Such an agent runs in a conversation the server does not keep, so
    nothing of the server asks the director about its actions. Each is
    asked about here, as an action of the agent of the org the chain of
    starting began at, and the agents that one has running are stopped
    with it.

    Attributes:
        guard: Why an agent of the org may not carry out an action, if it
            may not.
    """

    guard: Callable[[UUID, ActionEvent], str | None]
    _running: dict[UUID, list[LocalConversation]] = field(
        default_factory=dict, init=False
    )
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    def refusal(self, caller: UUID, event: ActionEvent) -> str | None:
        """Why ``caller`` may not carry out the action, if it may not. An
        action that cannot be checked is refused."""
        try:
            return self.guard(caller, event)
        except Exception:
            logger.exception("A sub-agent's action could not be checked")
            return NOT_CHECKED

    @contextmanager
    def held(self, caller: UUID, conversation: LocalConversation) -> Iterator[None]:
        """Run ``conversation`` held as ``caller``, an agent of the org.

        Raises:
            RuntimeError: The conversation has had a message already, so
                actions of it may have run unchecked.
        """

        def check(event: Event) -> None:
            if not isinstance(event, ActionEvent) or event.action is None:
                return
            reason = self.refusal(caller, event)
            if reason is not None:
                conversation.state.block_action(event.id, reason)

        conversation.add_callback(check)
        with self._lock:
            self._running.setdefault(caller, []).append(conversation)
        try:
            yield
        finally:
            with self._lock:
                running = self._running.get(caller, [])
                if conversation in running:
                    running.remove(conversation)
                if not running:
                    self._running.pop(caller, None)

    def running(self, caller: UUID) -> list[LocalConversation]:
        """The agents ``caller`` has running, and the ones those started."""
        with self._lock:
            return list(self._running.get(caller, []))

    def on_status(
        self, conversation_id: UUID, status: ConversationExecutionStatus
    ) -> None:
        """Pause the agents an agent of the org has running when it is
        paused itself: its tool call waits for them."""
        if status != ConversationExecutionStatus.PAUSED:
            return
        for conversation in self.running(conversation_id):
            try:
                conversation.pause()
            except Exception:
                logger.exception(
                    "Could not pause a sub-agent of conversation %s", conversation_id
                )
