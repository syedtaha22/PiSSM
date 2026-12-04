"""
Thread-safe rendezvous between a thread that sends a request and the
callback that delivers its answer.
"""

import threading
import time

LIVENESS_POLL_S = 0.25


class ResultStore:
    """
    Thread-safe map from request keys to results.

    The orchestrator creates a slot before sending a step, then waits on
    it. The callback servicer fills the slot when a worker delivers.
    """

    def __init__(self) -> None:
        self._slots: dict = {}
        self._lock = threading.Lock()

    def create_slot(self, key: str) -> threading.Event:
        """
        Reserve a slot.

        Parameters
        ----------
        key : str
            Request identifier.

        Returns
        -------
        threading.Event
            Set when the result arrives.
        """
        event = threading.Event()
        with self._lock:
            self._slots[key] = (event, None)
        return event

    def deliver(self, key: str, result) -> bool:
        """
        Store a result and wake the waiter.

        Parameters
        ----------
        key : str
            Request identifier.
        result : object
            The result to store.

        Returns
        -------
        bool
            False if no slot exists, for example because it timed out.
        """
        with self._lock:
            slot = self._slots.get(key)
            if slot is None:
                return False
            self._slots[key] = (slot[0], result)
        slot[0].set()
        return True

    def wait(
        self, key: str, timeout_s: float, poll=None, poll_s: float = LIVENESS_POLL_S
    ):
        """
        Block until a result arrives.

        Parameters
        ----------
        key : str
            Request identifier.
        timeout_s : float
            Longest wait in seconds.
        poll : callable or None
            Called every poll_s seconds while waiting. If it raises, the
            wait ends with that exception.
        poll_s : float
            Seconds between polls.

        Returns
        -------
        object
            The delivered result.

        Raises
        ------
        KeyError
            If no slot exists for the key.
        TimeoutError
            If nothing arrives in time.
        """
        with self._lock:
            slot = self._slots.get(key)
        if slot is None:
            raise KeyError(f"No slot for '{key}'")
        event = slot[0]
        deadline = time.monotonic() + timeout_s
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Timed out waiting for '{key}'")
                if event.wait(min(poll_s, remaining)):
                    break
                if poll is not None:
                    poll()
            with self._lock:
                return self._slots[key][1]
        finally:
            with self._lock:
                self._slots.pop(key, None)

    def discard(self, key: str) -> None:
        """
        Drop a slot without waiting.

        Parameters
        ----------
        key : str
            Request identifier.
        """
        with self._lock:
            self._slots.pop(key, None)
