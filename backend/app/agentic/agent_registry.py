"""Specialist metadata aligned with the nodes registered in the AXIS graph."""

from dataclasses import dataclass


@dataclass(frozen=True)
class SpecialistAgent:
    id: str
    name: str
    responsibility: str
    capabilities: tuple[str, ...]


SPECIALIST_AGENTS = (
    SpecialistAgent(
        id="data_understanding",
        name="Data Understanding",
        responsibility=(
            "Profiles a tabular dataset and interprets its structure, data "
            "types, and data-quality observations without modifying source data."
        ),
        capabilities=(
            (
                "profile_dataset(dataframe): row, column, type, missing-value, "
                "duplicate, and quality profiling"
            ),
            (
                "DataUnderstandingAgent.analyse_dataset(summary): evidence-based "
                "dataset and column interpretation"
            ),
        ),
    ),
    SpecialistAgent(
        id="data_processing",
        name="Data Processing",
        responsibility=(
            "Inspects tabular data and applies the configured duplicate and "
            "missing-value cleaning operations."
        ),
        capabilities=(
            (
                "inspect_dataset(dataframe): shape, columns, types, missing values, "
                "duplicates, and memory use"
            ),
            (
                "clean_dataset(dataframe): remove duplicates and use none, drop_rows, "
                "or fill for missing values"
            ),
        ),
    ),
    SpecialistAgent(
        id="analytics",
        name="Analytics",
        responsibility=(
            "Calculates descriptive, correlation, distribution, and optional "
            "grouped statistics, then explains the computed results."
        ),
        capabilities=(
            "descriptive_statistics(dataframe)",
            "correlation_analysis(dataframe, method): Pearson, Spearman, or Kendall",
            "distribution_analysis(dataframe)",
            "group_analysis(dataframe, group_by, metric)",
        ),
    ),
    SpecialistAgent(
        id="prediction",
        name="Prediction",
        responsibility=(
            "Trains and evaluates a supervised regression or classification model "
            "from explicitly supplied target and feature columns."
        ),
        capabilities=(
            "train_regression_model(dataframe, target, features, model, test_size)",
            "train_classification_model(dataframe, target, features, model, test_size)",
            "predict_values(trained_model, new_data)",
        ),
    ),
    SpecialistAgent(
        id="visualization",
        name="Visualization",
        responsibility=(
            "Builds requested Plotly charts from the supplied dataframe and "
            "summarizes the generated chart metadata."
        ),
        capabilities=(
            "histogram, bar, scatter, heatmap, box, and line chart generation",
            "Chart requests are validated against available columns and chart parameters",
        ),
    ),
    SpecialistAgent(
        id="research",
        name="Research",
        responsibility=(
            "Searches academic works and combines available source records with "
            "retrieved AXIS document context."
        ),
        capabilities=(
            "search_research_sources(query, limit, providers): OpenAlex and Crossref",
            "Synthesize returned academic records and supplied internal retrieval context",
        ),
    ),
    SpecialistAgent(
        id="reporting",
        name="Reporting",
        responsibility=(
            "Combines available specialist outputs and retrieved document evidence "
            "into an integrated report before the final response."
        ),
        capabilities=(
            "generate_report(agent_results): integrate available specialist outputs",
            "Sanitize unsupported objects and summarize visualization metadata",
        ),
    ),
)

SPECIALIST_AGENT_IDS = tuple(agent.id for agent in SPECIALIST_AGENTS)
PLAN_SELECTABLE_AGENT_IDS = tuple(
    agent_id for agent_id in SPECIALIST_AGENT_IDS if agent_id != "reporting"
)
