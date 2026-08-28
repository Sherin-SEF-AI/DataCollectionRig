"""Fitting a device's internal counter to ``CLOCK_MONOTONIC``.

Pure in the same sense as :mod:`blucap.engine.sync_monitor`: this module reads
no clock, opens no file, starts no thread and emits no event. The runtime feeds
it ``(counter, arrival)`` pairs and calls :meth:`CounterFit.evaluate` on the
existing one-second tick; turning the result into a JSONL line, a manifest
entry or an event is the engine's job. That separation is what makes the maths
exhaustively testable against synthetic drift with injected outliers.

The problem
-----------
For sample *k* the reader records a device counter ``c_k`` and a host arrival
time ``a_k``, and the true relationship is::

    a_k  =  alpha  +  beta * t_dev(c_k)  +  d_k  +  e_k

``alpha`` is the offset, ``beta`` the ratio of host to device clock rate
(reported as drift in ppm), ``e_k`` small symmetric noise -- and ``d_k`` is
transport latency, which is **strictly one-sided**. USB scheduling, the FTDI
latency timer and the Linux scheduler can only ever *delay* the observation of
a byte, never advance it. That asymmetry is the whole design.

Measured on this rig, ``/sys/bus/usb-serial/devices/ttyUSB0/latency_timer``
reads **16**, so the FTDI bridge holds bytes for up to 16 ms before delivering
them. At 100 Hz that is more than one full sample period: arrival time alone
cannot date a sample, and any estimator that treats ``d_k`` as symmetric noise
will report a number that is precise-looking and load-dependent.

Why not the obvious estimators
------------------------------
*Least squares (or its recursive form)* minimises squared error, so it fits the
**mean** of ``d_k``. The mean of a one-sided latency distribution moves with
system load -- six cameras ramping up their encode shifts the fitted offset
with no physical change whatsoever -- and one 50 ms scheduler stall visibly
drags the line. Rejected.

*A Kalman filter* requires a stated process noise and a stated measurement
covariance. The measurement noise here is emphatically not Gaussian: it is
one-sided, heavy-tailed and quantised by the latency timer. The filter's
reported covariance would therefore be a **fabricated uncertainty**, which is
the one thing this codebase never does. It also absorbs outliers into its state
rather than reporting them. Rejected, primarily on that ground.

The estimator used here
-----------------------
**Stage 1, lower-envelope decimation.** Device time is partitioned into fixed
bins (default 1 s). Each bin contributes exactly one *anchor*: the sample with
the smallest residual against the current line, i.e. the one that suffered the
least transport delay and is therefore closest to physical truth. This is the
same minimum-filter that NTP and chrony use, for the same reason.

**Stage 2, Theil-Sen on the anchors.** The median of pairwise slopes has a 29 %
breakdown point and needs no noise model. Naively it is O(n^2), which at 400 Hz
over 60 s would be 288 million pairs -- but decimation leaves ~60 anchors, so
it is ~1770 pairs and about a millisecond of plain Python.

**Uncertainty comes from the Kendall-tau variance**, not from percentiles of
the slope list, so the interval is a genuine distribution-free confidence
interval rather than a descriptive statistic dressed up as one.

Expected performance, stated so a reader can check it: with the udev rule
setting ``latency_timer`` to 1, anchor scatter is ~1 ms; 60 anchors over 60 s
give a slope interval of roughly ``1 ms / (60 s * sqrt(60)) ~= 2 ppm`` and an
interpolation error at the window centre of ``1 ms / sqrt(60) ~= 130 us``.
Without that rule every one of those degrades by about tenfold, which is why
the latency timer is read back at open and recorded.

The drift is time-varying, which is why this is published as a series
---------------------------------------------------------------------
Measured on this rig with a stationary MTi-3 at 100 Hz, evaluating the same
60 s sliding window every 15 s::

     t(s)   drift_ppm        CI68           residual p50
       30     +2.376   [ -3.283, +11.680]      0.430 ms
       45     -2.586   [ -4.620,  +1.260]      0.441 ms
       60     -3.219   [ -4.617,  -1.070]      0.430 ms
       75     -5.727   [ -7.113,  -4.336]      0.430 ms
       90     -5.434   [ -6.455,  -3.622]      0.412 ms
      105     -6.632   [ -8.196,  -5.099]      0.431 ms
      120     -7.174   [ -8.601,  -5.590]      0.443 ms
      135     -8.338   [ -9.804,  -6.746]      0.445 ms

The trajectory is smooth and monotonic, the intervals are tight and
consecutive estimates agree, and the residual scatter is flat throughout -- so
the estimator is stable and the *quantity itself* is moving. Contributions are
crystal warm-up in the device and NTP frequency discipline of the host: on
Linux, ``CLOCK_MONOTONIC`` **is** slewed by the kernel's NTP frequency
correction (only ``CLOCK_MONOTONIC_RAW`` is not).

Two consequences follow, and both shaped this design:

* **A single drift figure for a whole session would be a fiction.** The fit is
  therefore emitted once per second as a time series keyed by ``fit_epoch``,
  never collapsed to one number and never baked into a sample row.
* **``drift_ppm`` is the rate of the device against the disciplined host
  clock**, not the device crystal's absolute error. That is the correct
  quantity for aligning a sensor against the cameras, because the cameras are
  timestamped on the very same clock and any host-side slew is common-mode and
  cancels -- exactly as the six cameras' common-mode arrival wander does. It is
  *not* a figure to quote as a hardware specification.

A known limitation, stated because the interval will not show it
----------------------------------------------------------------
The minimum filter defeats latency that is *random*. It does not defeat latency
that is **periodic and correlated with the sample index**, because then the
least-delayed sample in every bin sits at a similar phase and the bias survives
decimation. Measured against a synthetic worst case -- a perfectly periodic
16 ms sawtooth with a 100 Hz sample rate, so the latency pattern repeats every
80 ms exactly -- the recovered drift was 36.78 ppm against a true 37.00 ppm, a
0.22 ppm bias that the confidence interval did **not** cover.

That is expected and is not a defect in the interval: a confidence interval
describes variance, never systematic bias. Real FTDI latency carries scheduler
and USB-frame jitter that breaks the correlation, so the effect is smaller in
practice, and 0.2 ppm is far below what matters here. It is recorded because
someone comparing the fit against an external reference deserves to know the
error budget has a term the CI does not contain.

What is deliberately not done
-----------------------------
The fitted time is **never written into the per-sample record**. Baking an
online estimate into an immutable capture bakes in whatever the estimate was
worth at that instant, irreversibly. The capture stores the raw counter and the
arrival stamps; this module's output is published as a time series alongside,
so a consumer can apply the best final fit -- or a better estimator invented
later -- to data already on disk. That is the same reasoning that makes
:mod:`blucap.sidecar` store ``pts_ns``, ``mono_ns`` and ``real_ns`` rather than
one reconciled timestamp.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Final

__all__ = ["Anchor", "TimeFit", "CounterFit"]

#: Anchors below this cannot support a slope estimate worth publishing.
_DEFAULT_MIN_ANCHORS: Final[int] = 20

#: Seconds the window must span before the slope is meaningful. A short span
#: divides a small time difference by an even smaller one and produces a
#: confident-looking number built from nothing.
_DEFAULT_MIN_SPAN_S: Final[float] = 20.0

#: Residuals retained for percentile reporting. Bounded so a 400 Hz sensor
#: cannot grow this without limit; large enough that the p95 is stable.
_RESIDUAL_SAMPLES: Final[int] = 4096

#: z for a ~68 % (one sigma) interval. Deliberately not 1.96: a one-sigma
#: interval is what an operator can compare against a residual scatter, and
#: inflating it to 95 % would make the fit look worse than it is for no gain.
_Z68: Final[float] = 1.0


@dataclass(frozen=True, slots=True)
class Anchor:
    """One retained least-delayed sample.

    Attributes:
        dev_ns: Device time in nanoseconds, from the unwrapped counter.
        mono_ns: ``CLOCK_MONOTONIC`` arrival stamp.
        source: Where the anchor came from. Today always ``"stream"``. A
            hardware PPS assert would be ``"pps"`` -- it is simply an anchor
            with a far better ``quality_ns``, and because anchors are already
            selected by minimum residual it would win its bin automatically,
            with no change to the selection rule and no schema change.
        quality_ns: The residual that won this bin. Smaller is better.
    """

    dev_ns: int
    mono_ns: int
    source: str
    quality_ns: float


@dataclass(frozen=True, slots=True)
class TimeFit:
    """Result of one fit evaluation.

    Every estimate is ``None`` until the fit converges. ``None`` never means
    zero: :attr:`unmeasurable_reason` says which condition is unmet, so
    "we could not measure" and "we measured zero" cannot be confused.

    Attributes:
        converged: Whether the estimates below carry information.
        unmeasurable_reason: Why not, when they do not. ``None`` once converged.
        anchors: Anchors in the window.
        samples_in_window: Samples considered since the last reset.
        span_s: Device-time span covered by the anchors.
        offset_ns: ``alpha`` -- host time at device time zero.
        offset_is_upper_bound: Always true while every anchor is stream-sourced.
            Transport latency is strictly positive and unmeasured, so the fitted
            offset is later than the truth. Reporting it as *the* offset would
            be a lie; it is an upper bound until a PPS anchor exists.
        drift_ppm: ``(beta - 1) * 1e6``. Unlike the offset this is **unbiased**:
            a constant latency cancels out of a slope entirely.
        drift_ppm_ci68_low / drift_ppm_ci68_high: Distribution-free interval
            from the Kendall-tau variance.
        residual_p50_ns / residual_p95_ns / residual_max_ns: Distribution of
            sample residuals about the fitted line. By construction these are
            the transport-latency distribution, and they are the honest answer
            to "how well is a sample timed?".
        anchor_sources: Count of anchors by source, so a PPS deployment is
            visible in the record.
        fit_epoch: Which continuous stretch of counter this fit describes.
    """

    converged: bool
    unmeasurable_reason: str | None
    anchors: int
    samples_in_window: int
    span_s: float
    offset_ns: float | None
    offset_is_upper_bound: bool
    drift_ppm: float | None
    drift_ppm_ci68_low: float | None
    drift_ppm_ci68_high: float | None
    residual_p50_ns: float | None
    residual_p95_ns: float | None
    residual_max_ns: float | None
    anchor_sources: dict[str, int]
    fit_epoch: int

    def to_dict(self) -> dict[str, object]:
        """JSON-safe form for ``sensor_health.jsonl`` and the manifest."""
        return {
            "converged": self.converged,
            "unmeasurable_reason": self.unmeasurable_reason,
            "anchors": self.anchors,
            "samples_in_window": self.samples_in_window,
            "span_s": round(self.span_s, 3),
            "offset_ns": self.offset_ns,
            "offset_is_upper_bound": self.offset_is_upper_bound,
            "drift_ppm": self.drift_ppm,
            "drift_ppm_ci68_low": self.drift_ppm_ci68_low,
            "drift_ppm_ci68_high": self.drift_ppm_ci68_high,
            "residual_p50_ns": self.residual_p50_ns,
            "residual_p95_ns": self.residual_p95_ns,
            "residual_max_ns": self.residual_max_ns,
            "anchor_sources": dict(self.anchor_sources),
            "fit_epoch": self.fit_epoch,
        }


def _percentile(ordered: list[float], q: float) -> float:
    """Nearest-rank percentile, matching :func:`blucap.reports.verify._percentile`."""
    if not ordered:
        raise ValueError("percentile of an empty sequence")
    rank = max(1, math.ceil(q * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]


class CounterFit:
    """Online fit of one device counter against ``CLOCK_MONOTONIC``.

    Not thread-safe by design: like :class:`blucap.sidecar.SidecarWriter` it is
    owned by the asyncio loop, and the reader thread never touches it.
    """

    __slots__ = (
        "_ticks_per_s", "_bin_ns", "_anchors", "_min_anchors", "_min_span_s",
        "_bin_key", "_bin_best", "_bin_best_res", "_beta", "_alpha",
        "_residuals", "_samples", "_epoch", "_base_dev_ns", "_base_mono_ns",
    )

    def __init__(
        self,
        *,
        ticks_per_second: int,
        bin_seconds: float = 1.0,
        window_bins: int = 60,
        min_anchors: int = _DEFAULT_MIN_ANCHORS,
        min_span_s: float = _DEFAULT_MIN_SPAN_S,
    ) -> None:
        """Create a fitter.

        Args:
            ticks_per_second: Device counter rate. 10000 for the Xsens
                ``SampleTimeFine``; 1000 for a GNSS ``iTOW`` in milliseconds.
            bin_seconds: Width of a decimation bin. One anchor survives each.
            window_bins: Bins retained, so the window is
                ``bin_seconds * window_bins`` seconds.
            min_anchors: Anchors required before the fit is published.
            min_span_s: Device-time span required before the fit is published.

        Raises:
            ValueError: If ``ticks_per_second`` is not positive, or the
                convergence gate could never be satisfied by the window.
        """
        if ticks_per_second <= 0:
            raise ValueError(f"ticks_per_second must be positive, got {ticks_per_second}")
        if min_anchors > window_bins:
            raise ValueError(
                f"min_anchors ({min_anchors}) exceeds window_bins ({window_bins}); "
                f"the fit could never converge"
            )
        self._ticks_per_s = ticks_per_second
        self._bin_ns = int(bin_seconds * 1e9)
        self._anchors: deque[Anchor] = deque(maxlen=window_bins)
        self._min_anchors = min_anchors
        self._min_span_s = min_span_s
        self._residuals: deque[tuple[int, int]] = deque(maxlen=_RESIDUAL_SAMPLES)
        self._epoch = 0
        self._reset_state()

    def _reset_state(self) -> None:
        self._bin_key: int | None = None
        self._bin_best: tuple[int, int] | None = None
        self._bin_best_res = math.inf
        self._beta = 1.0
        self._alpha: float | None = None
        self._samples = 0
        self._base_dev_ns: int | None = None
        self._base_mono_ns: int | None = None
        self._anchors.clear()
        self._residuals.clear()

    @property
    def fit_epoch(self) -> int:
        """Index of the current continuous stretch of counter."""
        return self._epoch

    def reset(self, *, new_epoch: bool = True) -> None:
        """Discard all state, starting a new fit epoch.

        Called when the counter cannot be continued across a discontinuity: a
        device reset, a USB re-enumeration, or a counter that moved backwards.
        A fit that silently spans such a break produces a drift figure that is
        nonsense and *looks* precise, which is worse than no figure at all.

        Args:
            new_epoch: Increment :attr:`fit_epoch`. Every recorded sample
                carries the epoch it was captured under, so a consumer applying
                a fit retroactively can never apply the wrong one.
        """
        if new_epoch:
            self._epoch += 1
        self._reset_state()

    def add(self, dev_ticks: int, mono_ns: int) -> None:
        """Feed one sample.

        Args:
            dev_ticks: Unwrapped device counter. Unwrapping is the runtime's
                job: this class must never see a value go backwards.
            mono_ns: ``CLOCK_MONOTONIC`` at the moment the bytes were read.
        """
        dev_ns = int(dev_ticks * 1_000_000_000 / self._ticks_per_s)
        if self._base_dev_ns is None:
            # Rebase both series so the fit works on small numbers. Raw
            # CLOCK_MONOTONIC on a long-running host is ~1e14 ns, and
            # differencing values that size in float64 throws away the
            # sub-microsecond detail the whole estimate depends on.
            self._base_dev_ns = dev_ns
            self._base_mono_ns = mono_ns
        assert self._base_mono_ns is not None

        rel_dev = dev_ns - self._base_dev_ns
        rel_mono = mono_ns - self._base_mono_ns
        self._samples += 1

        residual = rel_mono - self._beta * rel_dev
        # Retain the pair rather than a residual computed against whatever the
        # fit happened to be at the time: percentiles must describe the scatter
        # about ONE line, not a mixture of every line the fit has held.
        self._residuals.append((rel_dev, rel_mono))

        key = rel_dev // self._bin_ns if self._bin_ns else 0
        if self._bin_key is None:
            self._bin_key = key
        elif key != self._bin_key:
            self._close_bin()
            self._bin_key = key
            self._bin_best = None
            self._bin_best_res = math.inf

        if residual < self._bin_best_res:
            self._bin_best_res = residual
            self._bin_best = (rel_dev, rel_mono)

    def _close_bin(self) -> None:
        """Promote the least-delayed sample of the finished bin to an anchor."""
        if self._bin_best is None:
            return
        rel_dev, rel_mono = self._bin_best
        self._anchors.append(
            Anchor(dev_ns=rel_dev, mono_ns=rel_mono, source="stream", quality_ns=self._bin_best_res)
        )

    def evaluate(self) -> TimeFit:
        """Fit the current anchor window.

        Returns:
            A :class:`TimeFit`. Never raises: an unfittable window returns a
            record with ``converged=False`` and a reason, not an exception.
        """
        anchors = list(self._anchors)
        sources: dict[str, int] = {}
        for a in anchors:
            sources[a.source] = sources.get(a.source, 0) + 1

        span_s = 0.0
        if len(anchors) >= 2:
            span_s = (anchors[-1].dev_ns - anchors[0].dev_ns) / 1e9

        def unmeasurable(reason: str) -> TimeFit:
            return TimeFit(
                converged=False,
                unmeasurable_reason=reason,
                anchors=len(anchors),
                samples_in_window=self._samples,
                span_s=span_s,
                offset_ns=None,
                offset_is_upper_bound=True,
                drift_ppm=None,
                drift_ppm_ci68_low=None,
                drift_ppm_ci68_high=None,
                residual_p50_ns=None,
                residual_p95_ns=None,
                residual_max_ns=None,
                anchor_sources=sources,
                fit_epoch=self._epoch,
            )

        if len(anchors) < self._min_anchors:
            return unmeasurable(f"only {len(anchors)} anchors, need {self._min_anchors}")
        if span_s < self._min_span_s:
            return unmeasurable(f"span {span_s:.1f} s, need {self._min_span_s:.1f} s")

        slopes: list[float] = []
        for i in range(len(anchors)):
            ai = anchors[i]
            for j in range(i + 1, len(anchors)):
                aj = anchors[j]
                dt = aj.dev_ns - ai.dev_ns
                if dt > 0:
                    slopes.append((aj.mono_ns - ai.mono_ns) / dt)
        if not slopes:
            return unmeasurable("no anchor pair spans a positive device interval")

        slopes.sort()
        n = len(anchors)
        beta = _percentile(slopes, 0.5)
        alpha = _percentile(sorted(a.mono_ns - beta * a.dev_ns for a in anchors), 0.5)

        # Kendall-tau confidence interval. Distribution-free: it assumes only
        # that the pairwise slopes are exchangeable, which is exactly what the
        # one-sided latency lets us assume after the minimum filter.
        total_pairs = len(slopes)
        spread = _Z68 * math.sqrt(n * (n - 1) * (2 * n + 5) / 18.0)
        lo_i = max(0, min(total_pairs - 1, int(math.floor((total_pairs - spread) / 2.0))))
        hi_i = max(0, min(total_pairs - 1, int(math.ceil((total_pairs + spread) / 2.0))))

        self._beta = beta
        self._alpha = alpha

        # Residual of every retained sample about the fitted line. These are
        # the transport-latency distribution itself, and they are the honest
        # answer to "how well is any one sample timed?".
        residuals = sorted(rm - (alpha + beta * rd) for rd, rm in self._residuals)
        return TimeFit(
            converged=True,
            unmeasurable_reason=None,
            anchors=n,
            samples_in_window=self._samples,
            span_s=span_s,
            offset_ns=alpha + (self._base_mono_ns or 0) - beta * (self._base_dev_ns or 0),
            # True while every anchor came from the byte stream. A window made
            # entirely of PPS anchors would set this false -- a derived flag, so
            # adding PPS needs no schema change.
            offset_is_upper_bound=any(a.source != "pps" for a in anchors),
            drift_ppm=(beta - 1.0) * 1e6,
            drift_ppm_ci68_low=(slopes[lo_i] - 1.0) * 1e6,
            drift_ppm_ci68_high=(slopes[hi_i] - 1.0) * 1e6,
            residual_p50_ns=_percentile(residuals, 0.50) if residuals else None,
            residual_p95_ns=_percentile(residuals, 0.95) if residuals else None,
            residual_max_ns=residuals[-1] if residuals else None,
            anchor_sources=sources,
            fit_epoch=self._epoch,
        )
