"""
Session lifetime: release, saved states for prefix reuse, and idle reclamation.
"""

import logging
import time

import grpc
import numpy as np

from inference.runtime import ShardError
from proto.generated import inference_pb2 as pb
from worker.state import (
    MAX_SNAPSHOTS,
    MB,
    MIN_REUSE_TOKENS,
    Entry,
    Model,
    Snapshot,
    format_error,
)

logger = logging.getLogger(__name__)


class SessionManagement:
    """
    EndSession, saved session states and the reaper.

    Mixed into WorkerService, which supplies the attributes used here.
    """

    def end_chain(
        self,
        model: Model,
        session_id: str,
        snapshot_key: str = "",
        snapshot_tokens: int = 0,
        commit_keep: int = 0,
        tokens: np.ndarray | None = None,
    ) -> bool:
        """
        Release a session here and on every worker after this one.

        Parameters
        ----------
        model : Model
            The model.
        session_id : str
            The session.
        snapshot_key : str
            If not empty, keep a copy of the session's state under this key first.
        snapshot_tokens : int
            Tokens the state has consumed once commit_keep is applied.
        commit_keep : int
            Tokens of the last captured step to keep before the copy, zero for none.
        tokens : numpy.ndarray or None
            The tokens the state has consumed, kept with the copy on the first worker so a
            later prompt can be matched against it.

        Returns
        -------
        bool
            True if the session existed here.
        """
        with model.lock:
            entry = model.sessions.get(session_id)
            if entry is not None:
                if snapshot_key:
                    self._save_snapshot(
                        model, entry, snapshot_key, snapshot_tokens, commit_keep, tokens
                    )
                self._drop_session(model, session_id, entry)
        addr = model.request.next_worker_address
        if addr:
            try:
                self._pool.inference(addr).EndSession(
                    pb.EndSessionRequest(
                        model_name=model.name,
                        session_id=session_id,
                        snapshot_key=snapshot_key,
                        commit_keep=commit_keep,
                        snapshot_tokens=snapshot_tokens,
                    ),
                    timeout=5,
                )
            except grpc.RpcError as err:
                logger.warning("EndSession on %s failed: %s", addr, format_error(err))
        return entry is not None

    def _save_snapshot(
        self,
        model: Model,
        entry: Entry,
        key: str,
        n_tokens: int,
        commit_keep: int,
        tokens: np.ndarray | None,
    ) -> None:
        """
        Keep a copy of a session's state for later generations to start from.

        The copy is skipped when it does not fit the snapshot memory, when the session is
        busy, or when its state does not hold exactly n_tokens tokens. Called with the
        model lock held.

        Parameters
        ----------
        model : Model
            The model.
        entry : Entry
            The session to copy.
        key : str
            Name of the copy.
        n_tokens : int
            Tokens the state should hold after commit_keep is applied.
        commit_keep : int
            Tokens of the last captured step to keep first, zero for none.
        tokens : numpy.ndarray or None
            The consumed tokens, kept for matching on the first worker.
        """
        limit = self._limits.snapshot_mb * MB
        if limit <= 0 or entry.in_flight or model.shard is None or n_tokens < 1:
            return
        try:
            if commit_keep:
                entry.session.commit(commit_keep)
            if entry.session.pos != n_tokens:
                return
            nbytes = model.shard.session_bytes(n_tokens)
            if nbytes > limit:
                return
            old = model.snapshots.pop(key, None)
            if old is not None:
                old.session.close()
            while model.snapshots and (
                len(model.snapshots) >= MAX_SNAPSHOTS
                or sum(s.nbytes for s in model.snapshots.values()) + nbytes > limit
            ):
                model.snapshots.popitem(last=False)[1].session.close()
            if self._reserved_bytes() + nbytes > self._budget_bytes:
                return
            copy = model.shard.new_session(n_tokens)
            copy.copy_from(entry.session)
            model.snapshots[key] = Snapshot(copy, n_tokens, nbytes, tokens)
        except ShardError as err:
            logger.warning("could not save a snapshot of '%s': %s", model.name, err)

    def find_prefix(self, model: Model, prompt: np.ndarray):
        """
        Find the saved state that covers the longest prefix of a prompt.

        A state space model keeps only its latest state, so a saved state is used only when
        all of its tokens begin the prompt. A transformer keeps every position, so it can
        use the part of a saved state that the prompt shares.

        Parameters
        ----------
        model : Model
            The model.
        prompt : numpy.ndarray
            Prompt token ids.

        Returns
        -------
        tuple or None
            (key, tokens covered), or None if nothing useful is saved. At least one prompt
            token is always left to run.
        """
        partial = model.shard.spec.arch != "mamba"
        best = None
        with model.lock:
            for key, snap in model.snapshots.items():
                if snap.tokens is None:
                    continue
                limit = min(snap.n_tokens, len(prompt) - 1)
                if limit < 1:
                    continue
                same = snap.tokens[:limit] == prompt[:limit]
                if same.all():
                    n = limit
                elif partial:
                    n = int(np.argmin(same))
                else:
                    continue
                if not partial and n != snap.n_tokens:
                    continue
                if n >= MIN_REUSE_TOKENS and (best is None or n > best[1]):
                    best = (key, n)
        return best

    def drop_snapshot(self, model: Model, key: str) -> None:
        """
        Forget one saved state.

        Parameters
        ----------
        model : Model
            The model.
        key : str
            Name of the saved state.
        """
        with model.lock:
            snap = model.snapshots.pop(key, None)
            if snap is not None:
                snap.session.close()

    def _drop_snapshots(self) -> None:
        """
        Free every saved state, to make room for a shard.
        """
        for model in list(self._models.values()):
            with model.lock:
                for snap in model.snapshots.values():
                    snap.session.close()
                model.snapshots.clear()

    # --- sessions ------------------------------------------------------

    def _drop_session(self, model: Model, session_id: str, entry: Entry) -> None:
        """
        Free a session unless a step is still running on it.

        Parameters
        ----------
        model : Model
            The model.
        session_id : str
            Session key.
        entry : Entry
            The session entry.
        """
        with model.lock:
            if entry.in_flight:
                entry.end_requested = True
                return
            if model.sessions.get(session_id) is entry:
                del model.sessions[session_id]
            entry.session.close()

    def EndSession(self, request, context):
        """
        Release one session.

        Parameters
        ----------
        request : pissm.EndSessionRequest
            The session to end.
        context : grpc.ServicerContext
            The call context.

        Returns
        -------
        pissm.EndSessionResponse
            found is True if the session existed.
        """
        with self._lock:
            model = self._models.get(request.model_name)
        if model is None:
            return pb.EndSessionResponse(found=False)
        found = self.end_chain(
            model,
            request.session_id,
            request.snapshot_key,
            request.snapshot_tokens,
            request.commit_keep,
        )
        return pb.EndSessionResponse(found=found)

    def _reap_loop(self) -> None:
        """
        Reclaim sessions that have been idle longer than the TTL.
        """
        while not self._stop.wait(5.0):
            cutoff = time.monotonic() - self._limits.session_ttl_s
            with self._lock:
                models = list(self._models.values())
            for model in models:
                with model.lock:
                    stale = [
                        (sid, e)
                        for sid, e in model.sessions.items()
                        if not e.in_flight and e.last_used < cutoff
                    ]
                    for sid, entry in stale:
                        logger.info(
                            "reclaiming idle session %s on '%s'", sid, model.name
                        )
                        self._drop_session(model, sid, entry)
