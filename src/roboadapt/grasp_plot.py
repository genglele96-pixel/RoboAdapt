"""Export headless figures for grasp pulse experiments."""

from pathlib import Path

import numpy as np

from .grasp_analysis import BASELINE, POLICIES


_CENTERED = "grasp-centered"
_POLICY_LABELS = {
    BASELINE: "Gripper guard",
    _CENTERED: "Centered grip",
    "grasp-slow": "Slower lift",
    "grasp-centered-slow": "Centered + slower",
}
_NAVY = "#172d3c"
_MUTED = "#4d6473"
_GRID = "#dce5ea"
_BAND = "#f3f7f9"
_TEAL = "#007b70"
_RUST = "#b65020"
_BLUE = "#376b9d"
_METRICS = (
    ("success", "Completion", _TEAL, "o"),
    ("early_loss", "Early grasp loss", _RUST, "s"),
    ("workspace_exit", "Workspace exit", _BLUE, "D"),
)


def _heading(figure, title: str, subtitle: str) -> None:
    padding = 0.37
    width, height = figure.get_size_inches()
    figure.text(padding / width, 1 - 0.28 / height, title, va="top", fontsize=21, weight="bold")
    figure.text(padding / width, 1 - 0.66 / height, subtitle, va="top", fontsize=10.5, color=_MUTED)


def _footnote(figure, text: str) -> None:
    width, height = figure.get_size_inches()
    figure.text(0.37 / width, 0.16 / height, text, va="bottom", fontsize=8.6, color=_MUTED)


def _signed_angle(angle: float) -> float:
    return (angle + 180) % 360 - 180


def _angle_label(angle: float) -> str:
    return (f"{angle:+g}" if angle else "0").replace("-", "−") + "°"


def _payload_name(payload: str | None) -> str:
    return "Pooled" if payload is None else payload.replace("_", " ").capitalize()


def _stress_grid(figure, summary: dict) -> bool:
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.ticker import PercentFormatter

    records = [
        row for row in summary["cells"]
        if not row["clean"] and row["angle_deg"] is not None and row["force_n"] is not None
    ]
    if not records:
        return False

    present = {row["policy"] for row in records}
    policies = [policy for policy in (BASELINE, _CENTERED) if policy in present] or sorted(present)
    records = [row for row in records if row["policy"] in policies]
    payloads = list(dict.fromkeys(row.get("payload") for row in records))
    onsets = sorted({row["onset"] for row in records}, key=lambda phase: (phase != "early", str(phase)))
    angles = sorted({_signed_angle(row["angle_deg"]) for row in records})
    forces = sorted({row["force_n"] for row in records}, reverse=True)
    rows = [(policy, force) for policy in policies for force in forces]
    window_ms = summary.get("early_loss_window_ms", 50)
    index = {
        (row.get("payload"), row["policy"], row["onset"], row["force_n"], _signed_angle(row["angle_deg"])): row
        for row in records
    }

    width = max(6.4, 2.8 + len(onsets) * max(2, len(angles) * 0.69))
    height = 2.32 + len(payloads) * max(0.82, 0.49 * len(rows)) + 0.55 * (len(payloads) - 1)
    figure.set_size_inches(width, height)
    subtitle = f"Loss within {window_ms:g} ms of pulse onset · counts among observed pulses"
    if len(payloads) == 1 and payloads[0] is not None:
        subtitle = f"{_payload_name(payloads[0])} payload · {subtitle}"
    _heading(figure, "Grasp loss by pulse direction", subtitle)

    grid = figure.add_gridspec(
        len(payloads), len(onsets), left=1.77 / width, right=1 - 1.12 / width,
        top=1 - 1.38 / height, bottom=0.92 / height, wspace=0.14, hspace=0.55,
    )
    palette = LinearSegmentedColormap.from_list(
        "grasp_loss", ["#edf3f5", "#f6c587", "#d76f38", "#a33726", "#66172a"],
    )
    palette.set_bad("#f1f2f4")
    missing = False
    for payload_index, payload in enumerate(payloads):
        for onset_index, phase in enumerate(onsets):
            axis = figure.add_subplot(grid[payload_index, onset_index])
            values = np.full((len(rows), len(angles)), np.nan)
            for row_number, (policy, force) in enumerate(rows):
                for column_number, angle in enumerate(angles):
                    record = index.get((payload, policy, phase, force, angle))
                    label, color = "—", _MUTED
                    if record is not None and record["early_loss_n"]:
                        rate = record["early_loss_rate"]
                        values[row_number, column_number] = rate
                        label = f'{record["early_loss_count"]}/{record["early_loss_n"]}'
                        color = "white" if rate >= 0.60 else _NAVY
                    else:
                        missing = True
                    axis.text(
                        column_number, row_number, label,
                        ha="center", va="center", color=color, weight="bold", fontsize=10.5,
                    )
            image = axis.imshow(values, vmin=0, vmax=1, cmap=palette, aspect="auto", interpolation="nearest")
            if payload_index == 0:
                axis.set_title(f"{str(phase or 'Unspecified').capitalize()} pulse", pad=7, loc="left")
            axis.set_xticks(np.arange(len(angles)), [_angle_label(angle) for angle in angles])
            axis.set_yticks(np.arange(len(rows)), [f"{force:g} N" for _, force in rows])
            axis.tick_params(axis="x", labelbottom=(payload_index == len(payloads) - 1))
            axis.tick_params(axis="y", labelleft=(onset_index == 0))
            axis.set_xticks(np.arange(-0.5, len(angles)), minor=True)
            axis.set_yticks(np.arange(-0.5, len(rows)), minor=True)
            axis.grid(which="minor", color="white", linewidth=2.8)
            axis.tick_params(which="both", length=0)
            axis.spines[["left", "bottom"]].set_visible(False)
            for boundary in range(len(forces), len(rows), len(forces)):
                axis.axhline(boundary - 0.5, color="white", linewidth=6)
            if onset_index == 0:
                for policy_index, policy in enumerate(policies):
                    center = policy_index * len(forces) + (len(forces) - 1) / 2
                    axis.annotate(
                        _POLICY_LABELS.get(policy, policy), (0, center), xycoords=axis.get_yaxis_transform(),
                        xytext=(-37, 0), textcoords="offset points", ha="right", va="center",
                        fontsize=9.2, weight="bold",
                    )
                if len(payloads) > 1:
                    axis.annotate(
                        _payload_name(payload), (0, 1), xycoords="axes fraction",
                        xytext=(-101, 6), textcoords="offset points",
                        color=_MUTED, fontsize=9.5, weight="bold",
                    )

    colorbar_axis = figure.add_axes([1 - 0.94 / width, 0.92 / height, 0.11 / width, 1 - 2.3 / height])
    colorbar = figure.colorbar(image, cax=colorbar_axis, ticks=[0, 0.25, 0.5, 0.75, 1], format=PercentFormatter(1))
    colorbar.set_label("Observed loss rate", color=_MUTED, labelpad=9)
    colorbar.ax.tick_params(length=0, labelsize=8.6)
    colorbar.outline.set_visible(False)
    figure.text(0.5 + 0.32 / width, 0.40 / height, "Pulse angle relative to gripper opening axis", ha="center")
    if missing:
        _footnote(figure, "A dash indicates no eligible early-loss observations.")
    return True


def _paired_and_cycle(figure, summary: dict) -> bool:
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    paired = [
        row for row in summary["paired"] if row["scope"] == "stress" and row["policy"] == _CENTERED
    ]
    clean = [row for row in summary["aggregates"] if row["scope"] == "clean" and row["payload"] is None]
    if not paired and not clean:
        return False

    pooled = next((row for row in paired if row["payload"] is None), None)
    payloads = [row for row in paired if row["payload"] is not None]
    if pooled is not None and len(payloads) == 1 and pooled["cases"] == payloads[0]["cases"]:
        paired = payloads
    width = 10.7 if paired and clean else 6.9
    height = max(4.3, 2.42 + 0.51 * max(len(paired), len(clean)))
    figure.set_size_inches(width, height)
    title = "Grip centering under disturbances" if paired else "Cycle time without disturbances"
    subtitle = "Effects of adding grip centering to the gripper guard"
    if not paired:
        subtitle = "Episode lengths across all clean payload configurations"
    if pooled is not None:
        effect = pooled["effects"]["success"]
        stress = {
            row["policy"]: row for row in summary["aggregates"]
            if row["scope"] == "stress" and row["payload"] is None
        }
        count = effect["paired_episodes_per_policy"]
        if count and all(stress.get(policy, {}).get("episodes") == count for policy in (BASELINE, _CENTERED)):
            subtitle = (
                f"Completion with centering {stress[_CENTERED]['success_count']}/{count}  ·  "
                f"Gripper guard {stress[BASELINE]['success_count']}/{count}"
            )
    _heading(figure, title, subtitle)

    plot_count = 2 if paired and clean else 1
    grid = figure.add_gridspec(
        1, plot_count, left=1.35 / width, right=1 - 0.36 / width,
        top=1 - 1.63 / height, bottom=0.82 / height,
        wspace=0.62, width_ratios=[1.3, 1] if plot_count == 2 else None,
    )
    panel_index = 0
    if paired:
        axis = figure.add_subplot(grid[0, panel_index])
        panel_index += 1
        axis.set_title("Paired effects under pulses", loc="left", pad=27)
        axis.axvline(0, color="#8596a0", linewidth=1.1, zorder=1)
        max_effect = 0.0
        for offset, (metric, _, color, marker) in zip((-0.23, 0, 0.23), _METRICS):
            for y, row in enumerate(paired):
                effect = row["effects"][metric]
                estimate = effect["estimate"]
                if estimate is None:
                    continue
                lower, upper = effect["ci_low"], effect["ci_high"]
                max_effect = max(max_effect, abs(100 * estimate))
                if lower is not None and upper is not None:
                    max_effect = max(max_effect, abs(100 * lower), abs(100 * upper))
                    axis.hlines(y + offset, 100 * lower, 100 * upper, color=color, linewidth=1.8)
                    axis.vlines([100 * lower, 100 * upper], y + offset - 0.052, y + offset + 0.052, color=color)
                axis.scatter(100 * estimate, y + offset, color=color, marker=marker, s=32, zorder=3)
        legend = [
            Line2D([], [], color=color, marker=marker, linestyle="none", label=label, markersize=5)
            for _, label, color, marker in _METRICS
        ]
        axis.legend(
            handles=legend, loc="lower left", bbox_to_anchor=(0, 1.025), frameon=False,
            borderaxespad=0, ncol=len(legend), handletextpad=0.2, columnspacing=1, fontsize=8.7,
        )
        axis.xaxis.set_major_locator(MaxNLocator(nbins=5, symmetric=True))
        limit = max(1.0, max_effect * 1.14)
        axis.set_xlim(-limit, limit)
        axis.set_xlabel("Centered − guard (percentage points)")
        axis.set_yticks(np.arange(len(paired)), [_payload_name(row["payload"]) for row in paired])
        axis.set_ylim(len(paired) - 0.5, -0.5)
        for y in range(0, len(paired), 2):
            axis.axhspan(y - 0.5, y + 0.5, color=_BAND, zorder=0)
        axis.grid(axis="x", color=_GRID, linewidth=0.8)
    if clean:
        axis = figure.add_subplot(grid[0, panel_index])
        axis.set_title("Cycle time in clean episodes", loc="left", pad=27)
        order = {policy: place for place, policy in enumerate(POLICIES)}
        clean.sort(key=lambda row: order.get(row["policy"], len(order)))
        axis.set_yticks(np.arange(len(clean)), [_POLICY_LABELS.get(row["policy"], row["policy"]) for row in clean])
        axis.set_ylim(len(clean) - 0.5, -0.5)
        for y in range(0, len(clean), 2):
            axis.axhspan(y - 0.5, y + 0.5, color=_BAND, zorder=0)
        for y, row in enumerate(clean):
            median, tail = row["steps_p50"], row["steps_p95"]
            if median is not None and tail is not None:
                axis.hlines(y, median, tail, color=_BLUE, linewidth=2)
                axis.scatter(tail, y, facecolor="white", edgecolor=_BLUE, linewidth=1.45, s=51, zorder=3)
                axis.scatter(median, y, color=_BLUE, s=25, zorder=4)
        legend = [
            Line2D([], [], color=_BLUE, marker="o", linestyle="none", markersize=5, label="Median"),
            Line2D([], [], color=_BLUE, marker="o", linestyle="none", markersize=6, markerfacecolor="white", label="95th percentile"),
        ]
        axis.legend(
            handles=legend, loc="lower left", bbox_to_anchor=(0, 1.025), frameon=False,
            borderaxespad=0, ncol=len(legend), handletextpad=0.25, columnspacing=1, fontsize=8.7,
        )
        axis.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        axis.margins(x=0.12)
        axis.set_xlabel("Episode length (control steps)")
        axis.grid(axis="x", color=_GRID, linewidth=0.8)
    if paired:
        _footnote(figure, "Intervals show 95% bootstrap confidence limits for effects paired by seed and condition.")
    return True


def _contact_pair(figure, summary: dict, traces: list[dict]) -> bool:
    cases = {}
    for trace in traces:
        samples = [
            row for row in trace["samples"]
            if row.get("event_time_ms") is not None and row.get("contact_normal_n") is not None
        ]
        if samples:
            cases.setdefault((trace["case"], trace["seed"]), {})[trace["policy"]] = samples
    candidates = [
        (case, seed, policies) for (case, seed), policies in cases.items()
        if BASELINE in policies and _CENTERED in policies
    ]
    if not candidates:
        return False

    window_ms = summary.get("early_loss_window_ms", 50)

    def loss_time(samples: list[dict]) -> float | None:
        return min((
            row["event_time_ms"] for row in samples
            if 0 < row["event_time_ms"] <= window_ms and not row["grasped"]
        ), default=None)

    case, seed, policies = min(candidates, key=lambda item: (
        not (loss_time(item[2][BASELINE]) is not None and loss_time(item[2][_CENTERED]) is None),
        loss_time(item[2][BASELINE]) is None,
        item[1], item[0],
    ))
    condition = next((row for row in summary["cells"] if row["case"] == case), {})
    details = [
        _payload_name(condition["payload"]) if condition.get("payload") else None,
        f'{str(condition["onset"]).capitalize()} pulse' if condition.get("onset") else None,
        _angle_label(_signed_angle(condition["angle_deg"])) if condition.get("angle_deg") is not None else None,
        f'{condition["force_n"]:g} N' if condition.get("force_n") is not None else None,
    ] if condition else [case]
    subtitle = "  ·  ".join(detail for detail in [*details, f"Seed {seed}"] if detail is not None)
    figure.set_size_inches(8.6, 4.5)
    _heading(figure, "Finger contact through the pulse", subtitle)
    axes = figure.subplots(1, 2, sharex=True, sharey=True)
    figure.subplots_adjust(left=0.105, right=0.961, top=0.66, bottom=0.235, wspace=0.15)
    for axis, policy in zip(axes, (BASELINE, _CENTERED)):
        samples = policies[policy]
        times = [row["event_time_ms"] for row in samples]
        forces = np.asarray([row["contact_normal_n"] for row in samples])
        axis.axvspan(0, window_ms, color="#f8e9d9", zorder=0)
        axis.axvline(0, color="#6c7e88", linewidth=1, linestyle="--")
        for finger, (color, linestyle, marker) in enumerate(((_TEAL, "-", "o"), (_RUST, "--", "s"))):
            axis.plot(
                times, forces[:, finger], color=color, linestyle=linestyle, marker=marker,
                linewidth=1.65, markersize=3.5, label=f"Finger {finger + 1}",
            )
        first_loss = loss_time(samples)
        status = "No observed early loss" if first_loss is None else f"Grasp lost at {first_loss:g} ms"
        axis.set_title(_POLICY_LABELS[policy], loc="left", pad=23)
        axis.text(
            0, 1.035, status, transform=axis.transAxes, color=_MUTED if first_loss is None else _RUST, fontsize=9,
        )
        if first_loss is not None:
            axis.axvline(first_loss, color=_RUST, linewidth=1, linestyle=":", zorder=1)
        axis.grid(axis="y", color=_GRID, linewidth=0.8)
    axes[0].set_ylabel("Normal contact force (N)")
    figure.supxlabel("Time from pulse onset (ms)", y=0.091, fontsize=10.5)
    handles, labels = axes[-1].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.967, 0.87), frameon=False, ncol=2)
    _footnote(figure, f"Illustrative matched pair. Shading marks the {window_ms:g} ms early-loss window.")
    return True


def write_figures(summary: dict, traces: list[dict], output: Path) -> list[Path]:
    """Write publication figures as PNG and PDF beneath the output directory."""
    try:
        import matplotlib as mpl
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
    except ImportError as error:
        raise RuntimeError("Grasp figures require matplotlib") from error

    output = Path(output)
    paths = []
    with mpl.rc_context({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.axisbelow": True,
        "axes.labelcolor": _NAVY,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": _GRID,
        "xtick.color": _MUTED,
        "ytick.color": _MUTED,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "text.color": _NAVY,
        "pdf.fonttype": 42,
    }):
        for name, draw, args in (
            ("grasp_direction", _stress_grid, (summary,)),
            ("grasp_summary", _paired_and_cycle, (summary,)),
            ("grasp_contacts", _contact_pair, (summary, traces)),
        ):
            figure = Figure()
            FigureCanvasAgg(figure)
            if not draw(figure, *args):
                continue
            output.mkdir(parents=True, exist_ok=True)
            for extension in ("png", "pdf"):
                path = output / f"{name}.{extension}"
                metadata = {"CreationDate": None} if extension == "pdf" else None
                figure.savefig(path, dpi=220, metadata=metadata)
                paths.append(path)
    return paths
