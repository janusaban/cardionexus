"""Generate publication-quality ECG research visualizations."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from cardionexus.annotations import CLASS_NAMES

MODELS = (
    "logistic",
    "random_forest",
    "xgboost",
    "cnn",
)

STAGES = (
    "S1",
    "S2",
    "S3",
    "S4",
)

MODEL_NAMES = {
    "logistic": "Logistic Regression",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "cnn": "CNN",
}

MODEL_COLORS = {
    "logistic": "#0072B2",
    "random_forest": "#D55E00",
    "xgboost": "#009E73",
    "cnn": "#CC79A7",
}

MODEL_MARKERS = {
    "logistic": "o",
    "random_forest": "s",
    "xgboost": "^",
    "cnn": "D",
}

CLASS_COLORS = {
    "N": "#0072B2",
    "S": "#E69F00",
    "V": "#009E73",
    "F": "#CC79A7",
}


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "pdf.fonttype": 42,
})


def read_csv(path):
    """Read a research results table."""

    with path.open("r", newline="") as file:

        return list(
            csv.DictReader(file)
        )


def save_figure(fig, output_dir, filename):
    """Export a figure in PNG and PDF formats."""

    for extension in ["png", "pdf"]:

        path = (
            output_dir
            / f"{filename}.{extension}"
        )

        fig.savefig(
            path,
            dpi=400,
            bbox_inches="tight",
            facecolor="white",
        )

        print(f"Saved: {path}")

    plt.close(fig)


def model_lookup(rows):
    """Index aggregate results by model and stage."""

    return {
        (
            row["model"],
            row["stage"],
        ): row
        for row in rows
    }


def class_lookup(rows):
    """Index class-level results."""

    return {
        (
            row["model"],
            row["stage"],
            row["class"],
        ): row
        for row in rows
    }


def format_stage_axis(ax):
    """Format an input-stage axis."""

    ax.set_xlabel(
        "Cumulative input stage"
    )

    ax.set_xticks(
        range(len(STAGES)),
        STAGES,
    )

    ax.grid(
        axis="y",
        alpha=0.2,
    )


def figure_1_stage_comparison(
    summary,
    output_dir,
):
    """Reproduce Figure 1: Macro F1 across stages."""

    lookup = model_lookup(
        summary
    )

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    for model in MODELS:

        scores = [
            float(
                lookup[
                    model,
                    stage,
                ]["macro_f1"]
            )
            for stage in STAGES
        ]

        ax.plot(
            range(len(STAGES)),
            scores,
            color=MODEL_COLORS[model],
            marker=MODEL_MARKERS[model],
            linewidth=2,
            markersize=7,
            label=MODEL_NAMES[model],
        )

    format_stage_axis(ax)

    ax.set_ylabel("Macro F1")

    ax.set_ylim(0, 1)

    ax.set_title(
        "Held-out macro F1 across feature stages"
    )

    ax.legend(
        loc="best"
    )

    fig.tight_layout()

    save_figure(
        fig,
        output_dir,
        "figure_1_macro_f1_stages",
    )


def figure_2_class_f1(
    class_metrics,
    output_dir,
):
    """Reproduce Figure 2: Class-specific F1."""

    lookup = class_lookup(
        class_metrics
    )

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(10, 7),
        sharex=True,
        sharey=True,
    )

    for ax, model in zip(
        axes.flat,
        MODELS,
    ):

        for label in CLASS_NAMES:

            scores = [
                float(
                    lookup[
                        model,
                        stage,
                        label,
                    ]["f1"]
                )
                for stage in STAGES
            ]

            ax.plot(
                range(len(STAGES)),
                scores,
                color=CLASS_COLORS[label],
                marker="o",
                linewidth=1.8,
                label=label,
            )

        ax.set_title(
            MODEL_NAMES[model]
        )

        ax.set_ylabel("F1 score")

        ax.set_ylim(0, 1.03)

        format_stage_axis(ax)

    handles, labels = (
        axes.flat[0].get_legend_handles_labels()
    )

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
    )

    fig.suptitle(
        "Class-specific classification performance"
    )

    fig.tight_layout(
        rect=(0, 0.07, 1, 0.95)
    )

    save_figure(
        fig,
        output_dir,
        "figure_2_class_f1",
    )


def figure_3_operating_points(
    class_metrics,
    output_dir,
):
    """Reproduce Figure 3: Precision-recall operating points."""

    lookup = class_lookup(
        class_metrics
    )

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(10, 8),
    )

    for ax, label in zip(
        axes.flat,
        CLASS_NAMES,
    ):

        for model in MODELS:

            recall = [
                float(
                    lookup[
                        model,
                        stage,
                        label,
                    ]["recall"]
                )
                for stage in STAGES
            ]

            precision = [
                float(
                    lookup[
                        model,
                        stage,
                        label,
                    ]["precision"]
                )
                for stage in STAGES
            ]

            color = MODEL_COLORS[
                model
            ]

            ax.plot(
                recall,
                precision,
                color=color,
                linewidth=1.7,
                marker=".",
            )

            # S1 starting point.

            ax.scatter(
                recall[0],
                precision[0],
                facecolors="white",
                edgecolors=color,
                marker="o",
                s=60,
                zorder=3,
            )

            # S4 final point.

            ax.scatter(
                recall[-1],
                precision[-1],
                color=color,
                marker="s",
                s=55,
                zorder=4,
            )

        ax.set_title(
            f"Class {label}"
        )

        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")

        ax.set_xlim(0, 1.03)
        ax.set_ylim(0, 1.03)

        ax.grid(alpha=0.2)

    handles = [
        Line2D(
            [0],
            [0],
            color=MODEL_COLORS[model],
            linewidth=2,
            label=MODEL_NAMES[model],
        )
        for model in MODELS
    ]

    handles.extend([
        Line2D(
            [0],
            [0],
            marker="o",
            color="black",
            markerfacecolor="white",
            linestyle="None",
            label="S1 (start)",
        ),
        Line2D(
            [0],
            [0],
            marker="s",
            color="black",
            linestyle="None",
            label="S4 (end)",
        ),
    ])

    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
    )

    fig.suptitle(
        "Precision-recall operating points across stages"
    )

    fig.tight_layout(
        rect=(0, 0.10, 1, 0.95)
    )

    save_figure(
        fig,
        output_dir,
        "figure_3_operating_points",
    )


def figure_4_precision_recall(
    class_metrics,
    curves,
    output_dir,
):
    """Reproduce Figure 4: Final-stage PR curves."""

    lookup = class_lookup(
        class_metrics
    )

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(10, 8),
    )

    for ax, label in zip(
        axes.flat,
        CLASS_NAMES,
    ):

        for model in MODELS:

            prefix = (
                f"{model}_S4_{label}"
            )

            precision = curves[
                f"{prefix}_precision"
            ]

            recall = curves[
                f"{prefix}_recall"
            ]

            color = MODEL_COLORS[
                model
            ]

            row = lookup[
                model,
                "S4",
                label,
            ]

            ap = float(
                row["average_precision"]
            )

            ax.step(
                recall[::-1],
                precision[::-1],
                where="post",
                color=color,
                linewidth=1.6,
                label=(
                    f"{MODEL_NAMES[model]} "
                    f"(AP={ap:.3f})"
                ),
            )

            # Default classification operating point.

            ax.scatter(
                float(row["recall"]),
                float(row["precision"]),
                color=color,
                marker="o",
                s=35,
                zorder=4,
            )

        ax.set_title(
            f"Class {label}"
        )

        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")

        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)

        ax.grid(alpha=0.2)

        ax.legend(
            loc="best",
            fontsize=8,
        )

    fig.suptitle(
        "Final-stage precision-recall curves"
    )

    fig.tight_layout(
        rect=(0, 0, 1, 0.95)
    )

    save_figure(
        fig,
        output_dir,
        "figure_4_precision_recall",
    )


def figure_5_bootstrap_intervals(
    summary,
    output_dir,
):
    """Visualize record-bootstrap confidence intervals."""

    lookup = model_lookup(
        summary
    )

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(10, 7),
        sharex=True,
        sharey=True,
    )

    for ax, model in zip(
        axes.flat,
        MODELS,
    ):

        color = MODEL_COLORS[
            model
        ]

        for index, stage in enumerate(
            STAGES
        ):

            row = lookup[
                model,
                stage,
            ]

            score = float(
                row["macro_f1"]
            )

            lower = float(
                row["macro_f1_ci_low"]
            )

            upper = float(
                row["macro_f1_ci_high"]
            )

            ax.vlines(
                index,
                lower,
                upper,
                color=color,
                linewidth=2,
            )

            ax.hlines(
                [lower, upper],
                index - 0.08,
                index + 0.08,
                color=color,
            )

            ax.scatter(
                index,
                score,
                color=color,
                s=45,
                zorder=3,
            )

        ax.set_title(
            MODEL_NAMES[model]
        )

        ax.set_ylabel("Macro F1")

        ax.set_ylim(0, 1)

        format_stage_axis(ax)

    fig.suptitle(
        "Macro F1 with 95% record-bootstrap intervals"
    )

    fig.tight_layout(
        rect=(0, 0, 1, 0.95)
    )

    save_figure(
        fig,
        output_dir,
        "figure_5_bootstrap_intervals",
    )


def figure_6_paired_contrasts(
    contrasts,
    output_dir,
):
    """Plot the paired bootstrap differences."""

    fig, ax = plt.subplots(
        figsize=(10, 9)
    )

    labels = []

    for index, row in enumerate(
        contrasts
    ):

        new_model = row["new_model"]
        old_model = row["old_model"]

        new_stage = row["new_stage"]
        old_stage = row["old_stage"]

        difference = float(
            row["difference"]
        )

        lower = float(
            row["ci_low"]
        )

        upper = float(
            row["ci_high"]
        )

        color = MODEL_COLORS[
            new_model
        ]

        if new_model == old_model:

            label = (
                f"{MODEL_NAMES[new_model]}: "
                f"{new_stage} - {old_stage}"
            )

        else:

            label = (
                f"{MODEL_NAMES[new_model]} - "
                f"{MODEL_NAMES[old_model]} "
                f"({new_stage})"
            )

        labels.append(label)

        ax.hlines(
            index,
            lower,
            upper,
            color=color,
            linewidth=2,
        )

        ax.scatter(
            difference,
            index,
            color=color,
            s=45,
            zorder=3,
        )

    ax.axvline(
        0,
        color="black",
        linestyle="--",
        linewidth=1,
    )

    ax.set_yticks(
        range(len(labels)),
        labels,
    )

    ax.invert_yaxis()

    ax.set_xlabel(
        "Difference in macro F1"
    )

    ax.set_title(
        "Paired bootstrap contrasts with 95% intervals"
    )

    ax.grid(
        axis="x",
        alpha=0.2,
    )

    fig.tight_layout()

    save_figure(
        fig,
        output_dir,
        "figure_6_paired_contrasts",
    )


def figure_7_confusion_matrices(
    heldout_dir,
    output_dir,
):
    """Generate final-stage confusion matrices."""

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(10, 9),
        layout="constrained",
    )

    for ax, model in zip(
        axes.flat,
        MODELS,
    ):

        path = (
            heldout_dir
            / f"{model}_S4_metrics.json"
        )

        with path.open("r") as file:
            metrics = json.load(file)

        matrix = np.asarray(
            metrics["confusion_matrix"]
        )

        if metrics["class_names"] != list(
            CLASS_NAMES
        ):
            raise ValueError(
                "Incorrect confusion matrix class ordering."
            )

        support = matrix.sum(
            axis=1,
            keepdims=True,
        )

        percentages = np.divide(
            100.0 * matrix,
            support,
            out=np.zeros_like(
                matrix,
                dtype=float,
            ),
            where=support != 0,
        )

        image = ax.imshow(
            percentages,
            cmap="Blues",
            vmin=0,
            vmax=100,
        )

        for i in range(
            len(CLASS_NAMES)
        ):

            for j in range(
                len(CLASS_NAMES)
            ):

                value = percentages[
                    i,
                    j,
                ]

                ax.text(
                    j,
                    i,
                    (
                        f"{matrix[i, j]:,}\n"
                        f"{value:.1f}%"
                    ),
                    ha="center",
                    va="center",
                    fontsize=9,
                    color=(
                        "white"
                        if value > 55
                        else "black"
                    ),
                )

        ax.set_xticks(
            range(len(CLASS_NAMES)),
            CLASS_NAMES,
        )

        ax.set_yticks(
            range(len(CLASS_NAMES)),
            CLASS_NAMES,
        )

        ax.set_xlabel(
            "Predicted class"
        )

        ax.set_ylabel(
            "Reference class"
        )

        ax.set_title(
            MODEL_NAMES[model]
        )

    fig.colorbar(
        image,
        ax=axes,
        label="Row-normalized percentage",
        shrink=0.8,
    )

    fig.suptitle(
        "S4 held-out confusion matrices"
    )

    save_figure(
        fig,
        output_dir,
        "figure_7_confusion_matrices",
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--protocol",
        choices=["benchmark", "patient"],
        default="benchmark",
    )

    args = parser.parse_args()

    results_dir = (
        Path("results/research")
        / args.protocol
    )

    statistics_dir = (
        results_dir / "statistics"
    )

    heldout_dir = (
        results_dir / "heldout"
    )

    output_dir = (
        results_dir / "figures"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary = read_csv(
        statistics_dir
        / "model_summary.csv"
    )

    class_metrics = read_csv(
        statistics_dir
        / "class_metrics.csv"
    )

    contrasts = read_csv(
        statistics_dir
        / "paired_contrasts.csv"
    )

    figure_1_stage_comparison(
        summary,
        output_dir,
    )

    figure_2_class_f1(
        class_metrics,
        output_dir,
    )

    figure_3_operating_points(
        class_metrics,
        output_dir,
    )

    with np.load(
        statistics_dir / "pr_curves.npz",
        allow_pickle=False,
    ) as curves:

        figure_4_precision_recall(
            class_metrics,
            curves,
            output_dir,
        )

    figure_5_bootstrap_intervals(
        summary,
        output_dir,
    )

    figure_6_paired_contrasts(
        contrasts,
        output_dir,
    )

    figure_7_confusion_matrices(
        heldout_dir,
        output_dir,
    )

    print(
        "\nAll research figures generated."
    )


if __name__ == "__main__":
    main()