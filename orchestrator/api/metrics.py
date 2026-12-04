"""
Minimal Prometheus-format counters and histograms.
"""

import threading
from collections import defaultdict

_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0)


class Metrics:
    """
    Minimal Prometheus-format counters and histograms.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict = defaultdict(float)
        self._hist: dict = {}
        self._help: dict = {}

    def inc(self, name: str, value: float = 1.0, **labels) -> None:
        """
        Add to a counter.

        Parameters
        ----------
        name : str
            Metric name.
        value : float
            Amount to add.
        **labels
            Label values.
        """
        key = (name, tuple(sorted(labels.items())))
        with self._lock:
            self._counters[key] += value

    def observe(self, name: str, seconds: float) -> None:
        """
        Record a duration in a histogram.

        Parameters
        ----------
        name : str
            Metric name.
        seconds : float
            Observed duration.
        """
        with self._lock:
            counts, total, n = self._hist.get(name, ([0] * len(_BUCKETS), 0.0, 0))
            for i, bound in enumerate(_BUCKETS):
                if seconds <= bound:
                    counts[i] += 1
            self._hist[name] = (counts, total + seconds, n + 1)

    def render(self, gauges: dict | None = None) -> str:
        """
        Render all metrics in Prometheus text format.

        Parameters
        ----------
        gauges : dict or None
            Extra gauge samples as {name: value} or
            {name: [(labels_dict, value), ...]}.

        Returns
        -------
        str
            The exposition text.
        """
        lines = []
        with self._lock:
            names = sorted({k[0] for k in self._counters})
            for name in names:
                lines.append(f"# TYPE {name} counter")
                for (n, labels), v in sorted(self._counters.items()):
                    if n == name:
                        lines.append(f"{n}{_fmt(dict(labels))} {v}")
            for name, (counts, total, n) in sorted(self._hist.items()):
                lines.append(f"# TYPE {name} histogram")
                for bound, c in zip(_BUCKETS, counts):
                    lines.append(f'{name}_bucket{{le="{bound}"}} {c}')
                lines.append(f'{name}_bucket{{le="+Inf"}} {n}')
                lines.append(f"{name}_sum {total}")
                lines.append(f"{name}_count {n}")
        for name, value in sorted((gauges or {}).items()):
            lines.append(f"# TYPE {name} gauge")
            samples = value if isinstance(value, list) else [({}, value)]
            for labels, v in samples:
                lines.append(f"{name}{_fmt(labels)} {v}")
        return "\n".join(lines) + "\n"


def _fmt(labels: dict) -> str:
    """
    Format a label set for the exposition format.

    Parameters
    ----------
    labels : dict
        Label names and values.

    Returns
    -------
    str
        Text such as {a="1",b="2"}, or an empty string.
    """
    if not labels:
        return ""
    body = ",".join(
        f'{k}="{str(v).replace(chr(92), "").replace(chr(34), "")}"'
        for k, v in sorted(labels.items())
    )
    return "{" + body + "}"
