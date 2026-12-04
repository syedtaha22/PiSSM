"""
Persistent gRPC channels shared across calls.

Opening a channel per call costs a TCP and HTTP/2 handshake, which
dominates the latency of a one-token pipeline step. ChannelPool keeps
one channel per peer address and reuses it, with keepalive pings so a
dead peer is noticed within seconds.
"""

import threading

import grpc

from proto.generated import inference_pb2_grpc

DEFAULT_MAX_MESSAGE_BYTES = 64 * 1024 * 1024


def channel_options(max_message_bytes: int = DEFAULT_MAX_MESSAGE_BYTES) -> list:
    """
    gRPC channel options for client channels.

    Parameters
    ----------
    max_message_bytes : int
        Largest message accepted or sent.

    Returns
    -------
    list[tuple]
        Option pairs.
    """
    return [
        ("grpc.max_send_message_length", max_message_bytes),
        ("grpc.max_receive_message_length", max_message_bytes),
        ("grpc.keepalive_time_ms", 20000),
        ("grpc.keepalive_timeout_ms", 8000),
        ("grpc.keepalive_permit_without_calls", 1),
        ("grpc.http2.max_pings_without_data", 0),
        ("grpc.initial_reconnect_backoff_ms", 200),
        ("grpc.max_reconnect_backoff_ms", 3000),
    ]


def server_options(max_message_bytes: int = DEFAULT_MAX_MESSAGE_BYTES) -> list:
    """
    gRPC server options.

    Parameters
    ----------
    max_message_bytes : int
        Largest message accepted or sent.

    Returns
    -------
    list[tuple]
        Option pairs.
    """
    return [
        ("grpc.max_send_message_length", max_message_bytes),
        ("grpc.max_receive_message_length", max_message_bytes),
        ("grpc.keepalive_permit_without_calls", 1),
        ("grpc.http2.min_recv_ping_interval_without_data_ms", 10000),
        ("grpc.http2.max_pings_without_data", 0),
    ]


class ChannelPool:
    """
    Cache of one channel and stub set per peer address.

    Parameters
    ----------
    max_message_bytes : int
        Largest message accepted or sent.
    """

    def __init__(self, max_message_bytes: int = DEFAULT_MAX_MESSAGE_BYTES) -> None:
        self._options = channel_options(max_message_bytes)
        self._channels: dict[str, grpc.Channel] = {}
        self._lock = threading.Lock()

    def channel(self, address: str) -> grpc.Channel:
        """
        Channel to a peer, opened on first use.

        Parameters
        ----------
        address : str
            Peer host:port.

        Returns
        -------
        grpc.Channel
            The shared channel.
        """
        with self._lock:
            ch = self._channels.get(address)
            if ch is None:
                ch = grpc.insecure_channel(address, options=self._options)
                self._channels[address] = ch
            return ch

    def inference(self, address: str) -> inference_pb2_grpc.InferenceServiceStub:
        """
        InferenceService stub for a peer.

        Parameters
        ----------
        address : str
            Peer host:port.

        Returns
        -------
        inference_pb2_grpc.InferenceServiceStub
            The stub.
        """
        return inference_pb2_grpc.InferenceServiceStub(self.channel(address))

    def callback(self, address: str) -> inference_pb2_grpc.PipelineCallbackServiceStub:
        """
        PipelineCallbackService stub for a peer.

        Parameters
        ----------
        address : str
            Peer host:port.

        Returns
        -------
        inference_pb2_grpc.PipelineCallbackServiceStub
            The stub.
        """
        return inference_pb2_grpc.PipelineCallbackServiceStub(self.channel(address))

    def drop(self, address: str) -> None:
        """
        Close and forget the channel to one peer.

        Parameters
        ----------
        address : str
            Peer host:port.
        """
        with self._lock:
            ch = self._channels.pop(address, None)
        if ch is not None:
            ch.close()

    def close(self) -> None:
        """
        Close every channel.
        """
        with self._lock:
            channels = list(self._channels.values())
            self._channels.clear()
        for ch in channels:
            ch.close()
