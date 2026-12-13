
from pathlib import Path
import json
import csv
import re

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE


# ============================================================
# 1. PROJECT PATHS AND PRESENTATION SETTINGS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

OUTPUT_DIR = BASE_DIR / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"
MAPS_DIR = OUTPUT_DIR / "maps"
REPORTS_DIR = OUTPUT_DIR / "reports"
DATA_DIR = BASE_DIR / "data" / "processed"

PRESENTATION_PATH = BASE_DIR / "Road_Accident_Prediction_Kenya_Defence.pptx"

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)

# Theme colours
NAVY = RGBColor(15, 31, 54)
DARK_BLUE = RGBColor(24, 48, 75)
TEAL = RGBColor(0, 166, 166)
LIGHT_TEAL = RGBColor(174, 231, 226)
GOLD = RGBColor(232, 184, 74)
WHITE = RGBColor(255, 255, 255)
LIGHT_GREY = RGBColor(239, 243, 247)
MID_GREY = RGBColor(183, 194, 204)
DARK_GREY = RGBColor(62, 75, 89)
RED = RGBColor(190, 76, 76)

FONT = "Aptos"


# ============================================================
# 2. READ AVAILABLE PROJECT EVALUATION FILES
# ============================================================

def read_json_file(path):
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    except Exception:
        return {}


road_metrics = read_json_file(
    REPORTS_DIR / "improved_road_model_evaluation.json"
)

geo_metrics = read_json_file(
    REPORTS_DIR / "geographical_validation_metrics.json"
)

forecast_metrics = {}

for candidate in [
    REPORTS_DIR / "monthly_forecast_evaluation.json",
    REPORTS_DIR / "monthly_forecasting_evaluation.json",
    REPORTS_DIR / "forecast_evaluation.json",
]:
    if candidate.exists():
        forecast_metrics = read_json_file(candidate)
        break


def find_metric(data, possible_names, fallback):
    """Find a metric despite minor differences in JSON key naming."""
    if not isinstance(data, dict):
        return fallback

    normalized = {
        re.sub(r"[^a-z0-9]", "", str(key).lower()): value
        for key, value in data.items()
    }

    for name in possible_names:
        key = re.sub(r"[^a-z0-9]", "", name.lower())
        if key in normalized:
            try:
                return float(normalized[key])
            except (TypeError, ValueError):
                return normalized[key]

    return fallback


road_accuracy = find_metric(
    road_metrics,
    ["accuracy", "test_accuracy"],
    0.807673
)

road_macro_f1 = find_metric(
    road_metrics,
    ["macro_f1", "f1_macro", "test_macro_f1"],
    0.807357
)

geo_macro_f1 = find_metric(
    geo_metrics,
    ["macro_f1", "f1_macro", "geographical_macro_f1"],
    0.2402
)

forecast_mae = find_metric(
    forecast_metrics,
    ["mae", "mean_absolute_error"],
    22.7060
)

forecast_rmse = find_metric(
    forecast_metrics,
    ["rmse", "root_mean_squared_error"],
    32.4317
)

forecast_r2 = find_metric(
    forecast_metrics,
    ["r2", "r_squared", "r2_score"],
    0.18051
)

forecast_wape = find_metric(
    forecast_metrics,
    ["wape", "weighted_absolute_percentage_error"],
    16.5185
)

forecast_cv_mae = find_metric(
    forecast_metrics,
    ["cv_mean_mae", "cross_validation_mean_mae"],
    25.0257
)


# ============================================================
# 3. PRESENTATION HELPER FUNCTIONS
# ============================================================

def add_background(slide, color=NAVY):
    background = slide.background
    fill = background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_text(
    slide,
    text,
    x,
    y,
    w,
    h,
    size=18,
    color=WHITE,
    bold=False,
    align=PP_ALIGN.LEFT,
    font=FONT,
):
    box = slide.shapes.add_textbox(
        Inches(x), Inches(y), Inches(w), Inches(h)
    )

    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)

    paragraph = tf.paragraphs[0]
    paragraph.alignment = align

    run = paragraph.add_run()
    run.text = str(text)
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color

    return box


def add_title(slide, title, subtitle=None):
    add_text(
        slide, title,
        0.65, 0.35, 12.0, 0.65,
        size=27, bold=True, color=WHITE
    )

    # Accent bar: solid fill is required before setting colour.
    accent_bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        Inches(0.68), Inches(1.10),
        Inches(1.25), Inches(0.055),
    )
    accent_bar.fill.solid()
    accent_bar.fill.fore_color.rgb = TEAL
    accent_bar.line.fill.background()

    if subtitle:
        add_text(
            slide, subtitle,
            0.68, 1.22, 11.9, 0.45,
            size=12, color=LIGHT_TEAL
        )


def add_footer(slide, slide_number):
    add_text(
        slide,
        "AI-POWERED ROAD ACCIDENT PREDICTION AND RISK MAPPING SYSTEM FOR KENYA",
        0.65, 7.12, 10.8, 0.18,
        size=7, color=MID_GREY
    )
    add_text(
        slide, str(slide_number),
        12.15, 7.08, 0.45, 0.22,
        size=9, color=GOLD, align=PP_ALIGN.RIGHT
    )


def new_slide(title=None, subtitle=None, background=NAVY):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_background(slide, background)

    if title:
        add_title(slide, title, subtitle)

    add_footer(slide, len(prs.slides))
    return slide


def add_bullets(slide, items, x=0.9, y=1.85, w=11.5, h=4.8,
                size=20, color=WHITE, gap=13):
    box = slide.shapes.add_textbox(
        Inches(x), Inches(y), Inches(w), Inches(h)
    )

    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = Inches(0.08)
    tf.margin_right = Inches(0.08)

    for index, item in enumerate(items):
        p = tf.paragraphs[0] if index == 0 else tf.add_paragraph()
        p.text = "•  " + str(item)
        p.font.name = FONT
        p.font.size = Pt(size)
        p.font.color.rgb = color
        p.space_after = Pt(gap)
        p.level = 0

    return box


def add_card(slide, heading, body, x, y, w, h,
             accent=TEAL, body_size=15):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(x), Inches(y), Inches(w), Inches(h)
    )

    shape.fill.solid()
    shape.fill.fore_color.rgb = DARK_BLUE
    shape.line.color.rgb = accent
    shape.line.width = Pt(1.4)

    add_text(
        slide, heading,
        x + 0.18, y + 0.15, w - 0.36, 0.45,
        size=17, bold=True, color=accent
    )

    add_text(
        slide, body,
        x + 0.18, y + 0.72, w - 0.36, h - 0.85,
        size=body_size, color=WHITE
    )


def add_metric_card(slide, heading, value, explanation, x, y, w=2.8):
    add_card(
        slide,
        heading,
        f"{value}\n\n{explanation}",
        x, y, w, 1.75,
        accent=GOLD,
        body_size=17
    )


def add_image_if_found(slide, folders, keywords, x, y, w, h):
    """Insert the first relevant image found in project output folders."""
    image_extensions = {".png", ".jpg", ".jpeg"}

    candidates = []
    for folder in folders:
        if folder.exists():
            candidates.extend(
                file for file in folder.rglob("*")
                if file.is_file() and file.suffix.lower() in image_extensions
            )

    for keyword in keywords:
        for image_path in candidates:
            if keyword.lower() in image_path.stem.lower():
                slide.shapes.add_picture(
                    str(image_path),
                    Inches(x), Inches(y),
                    width=Inches(w),
                    height=Inches(h)
                )
                return image_path

    add_card(
        slide,
        "Project visual",
        "No matching saved image was found automatically.\n\n"
        "Add the relevant project screenshot or figure to this slide "
        "after generating the presentation.",
        x, y, w, h,
        accent=GOLD,
        body_size=12
    )
    return None


def add_section_slide(title, subtitle):
    slide = new_slide(background=DARK_BLUE)
    add_text(
        slide, title,
        0.9, 2.5, 11.5, 1.0,
        size=34, bold=True, color=WHITE,
        align=PP_ALIGN.CENTER
    )
    add_text(
        slide, subtitle,
        1.2, 3.7, 10.9, 0.8,
        size=18, color=LIGHT_TEAL,
        align=PP_ALIGN.CENTER
    )
    return slide


# ============================================================
# 4. TITLE AND INTRODUCTION
# ============================================================

slide = new_slide(background=NAVY)

add_text(
    slide,
    "AI-POWERED ROAD ACCIDENT\nPREDICTION AND RISK MAPPING\nSYSTEM FOR KENYA",
    0.85, 1.15, 11.7, 2.3,
    size=31, bold=True, color=WHITE,
    align=PP_ALIGN.CENTER
)

add_text(
    slide,
    "UNDERGRADUATE RESEARCH PROJECT DEFENCE",
    1.0, 3.75, 11.3, 0.5,
    size=17, bold=True, color=GOLD,
    align=PP_ALIGN.CENTER
)

add_text(
    slide,
    "Samantha Masaki Nyatichi\n"
    "BSc Data Science and Analytics\n"
    "United States International University-Africa\n"
    "Supervisor: Dr. Gabriel Okello\n"
    "December 2026",
    1.2, 4.45, 10.9, 1.65,
    size=15, color=LIGHT_TEAL,
    align=PP_ALIGN.CENTER
)


# ============================================================
# 5. PRESENTATION ROADMAP
# ============================================================

slide = new_slide("Presentation Roadmap")

add_bullets(slide, [
    "Background, problem statement and research objectives",
    "Research scope, data sources and methodology",
    "Data preparation, exploration and spatial integration",
    "Road-segment historical intensity classification",
    "Monthly reported-crash forecasting",
    "System implementation and dashboard demonstration",
    "Evaluation, limitations, conclusions and recommendations",
], size=20)


# ============================================================
# 6. BACKGROUND
# ============================================================

slide = new_slide(
    "Background",
    "Understanding the road safety challenge"
)

add_bullets(slide, [
    "Road accidents create significant social, economic and public-safety challenges.",
    "Historical accident reports can help reveal temporal and geographical patterns.",
    "Road-network information provides context about the physical road environment.",
    "Data analytics and machine learning can support the exploration of reported crash patterns.",
    "Interactive maps and dashboards can make analytical results easier to interpret.",
], size=19)


# ============================================================
# 7. PROBLEM STATEMENT
# ============================================================

slide = new_slide("Problem Statement")

add_bullets(slide, [
    "Road safety analysis requires information about where and when crashes are reported.",
    "Accident records and road-network information are often stored in separate datasets.",
    "Raw records are difficult to interpret without cleaning, analysis and visualisation.",
    "There is a need for an integrated analytical system to explore reported crash patterns.",
    "The system must communicate uncertainty and data coverage limitations responsibly.",
], size=19)


# ============================================================
# 8. RESEARCH GAP
# ============================================================

slide = new_slide("Research Gap")

add_bullets(slide, [
    "A need to integrate reported crash records with road-network attributes.",
    "A need to explore historical crash intensity at matched road-segment level.",
    "A need to examine monthly patterns in reported crash counts.",
    "A need to present spatial and predictive-model outputs in an interactive interface.",
    "A need to evaluate whether model performance transfers to unseen geographical areas.",
], size=19)


# ============================================================
# 9. AIM
# ============================================================

slide = new_slide("Research Aim")

add_text(
    slide,
    "To develop an AI-powered analytical system that explores reported "
    "road accident patterns in Kenya through data analysis, road-network "
    "integration, machine learning, monthly forecasting and interactive "
    "risk-oriented visualisation.",
    1.0, 2.0, 11.2, 2.6,
    size=25, color=WHITE,
    align=PP_ALIGN.CENTER
)


# ============================================================
# 10. SPECIFIC OBJECTIVES
# ============================================================

slide = new_slide("Specific Objectives")

add_bullets(slide, [
    "Prepare and explore historical reported road accident data.",
    "Integrate crash records with relevant road-network attributes.",
    "Develop a machine-learning model to classify historical crash intensity on matched road segments.",
    "Develop a model to forecast monthly reported crash counts.",
    "Build an interactive dashboard for exploring results, maps and model outputs.",
    "Evaluate model performance and communicate the limitations of the data and methods.",
], size=18)


# ============================================================
# 11. RESEARCH QUESTIONS
# ============================================================

slide = new_slide("Research Questions")

add_bullets(slide, [
    "What temporal and spatial patterns are present in the available reported crash records?",
    "How can reported crash records be integrated with road-network attributes?",
    "How effectively can road segments be classified by historical reported-crash intensity?",
    "How accurately can monthly reported crash counts be forecast from historical patterns?",
    "How can the analytical results be presented through an interactive decision-support dashboard?",
], size=18)


# ============================================================
# 12. SCOPE AND BOUNDARIES
# ============================================================

slide = new_slide("Research Scope and Boundaries")

add_bullets(slide, [
    "The project uses secondary datasets rather than collecting information directly from individuals.",
    "The crash dataset contains 31,064 reported records from 8 August 2012 to 12 July 2023.",
    "The available crowdsourced crash records are concentrated mainly in Nairobi and nearby areas.",
    "OpenStreetMap data provides road-network geometry and selected road attributes.",
    "The monthly forecast is based on historical reported counts, not live traffic or official future projections.",
    "The road classifier estimates historical reported-crash intensity categories, not accident probabilities.",
], size=17)


# ============================================================
# 13. RESEARCH DESIGN
# ============================================================

slide = new_slide("Research Design and Methodology")

add_bullets(slide, [
    "Quantitative research design using secondary datasets.",
    "Data acquisition and inspection.",
    "Data cleaning, transformation and quality checks.",
    "Exploratory data analysis and geographical visualisation.",
    "Spatial matching of crash reports to road segments.",
    "Machine-learning model development and evaluation.",
    "Monthly time-series forecasting and dashboard implementation.",
], size=18)


# ============================================================
# 14. DATA SOURCES
# ============================================================

slide = new_slide("Data Sources")

add_card(
    slide, "Ma3Route crash reports",
    "Crowdsourced reported crash records used for historical temporal "
    "and spatial analysis.",
    0.7, 1.85, 3.8, 2.0, accent=TEAL
)

add_card(
    slide, "OpenStreetMap",
    "Road-network geometry and attributes used to describe matched "
    "road segments.",
    4.75, 1.85, 3.8, 2.0, accent=GOLD
)

add_card(
    slide, "KNBS contextual data",
    "Annual aggregate road-safety statistics used as contextual "
    "background, not as geolocated crash records.",
    8.8, 1.85, 3.8, 2.0, accent=LIGHT_TEAL
)

add_card(
    slide, "Rainfall data",
    "Monthly rainfall information explored as contextual information. "
    "It was not spatially joined to individual crash records.",
    2.75, 4.25, 3.8, 1.8, accent=GOLD
)

add_card(
    slide, "Important distinction",
    "These sources have different geographic and temporal coverage. "
    "They should not be treated as one complete national crash database.",
    6.8, 4.25, 3.8, 1.8, accent=RED
)


# ============================================================
# 15. DATASET PROFILE
# ============================================================

slide = new_slide("Reported Crash Dataset Profile")

add_metric_card(
    slide, "Reported records", "31,064",
    "Available crowdsourced crash reports", 0.75, 2.0
)

add_metric_card(
    slide, "Start date", "8 Aug 2012",
    "Beginning of the available record period", 3.9, 2.0
)

add_metric_card(
    slide, "End date", "12 Jul 2023",
    "Latest date in the available dataset", 7.05, 2.0
)

add_metric_card(
    slide, "Coverage", "Limited",
    "Mainly Nairobi and nearby areas", 10.2, 2.0
)

add_text(
    slide,
    "The dataset represents reported incidents, not every road accident "
    "that occurred. Reporting behaviour and geographical coverage may "
    "affect the patterns observed.",
    1.0, 4.55, 11.2, 1.1,
    size=18, color=LIGHT_TEAL,
    align=PP_ALIGN.CENTER
)


# ============================================================
# 16. DATA PREPARATION
# ============================================================

slide = new_slide("Data Preparation and Quality Checks")

add_bullets(slide, [
    "Inspected source columns, data types and missing values.",
    "Checked date and time fields for consistency.",
    "Reviewed geographical coordinates and removed invalid locations.",
    "Checked duplicate and incomplete records where applicable.",
    "Standardised fields required for temporal and spatial analysis.",
    "Prepared clean datasets for mapping, modelling and dashboard use.",
], size=18)


# ============================================================
# 17. EXPLORATORY DATA ANALYSIS
# ============================================================

slide = new_slide("Exploratory Data Analysis")

add_bullets(slide, [
    "Examined reported crash counts over time.",
    "Explored the distribution of reports across available geographical locations.",
    "Reviewed patterns by available time and date attributes.",
    "Used visualisation to identify concentrations and changes in reporting.",
    "Interpreted observed patterns in light of the crowdsourced nature of the data.",
], size=18)


# ============================================================
# 18. TEMPORAL ANALYSIS VISUAL
# ============================================================

slide = new_slide(
    "Temporal Analysis",
    "Historical reported crash patterns"
)

add_image_if_found(
    slide,
    [FIGURES_DIR, REPORTS_DIR],
    ["monthly", "temporal", "yearly", "trend", "time_series"],
    1.0, 1.85, 7.0, 4.6
)

add_card(
    slide,
    "Interpretation",
    "Temporal patterns describe the distribution of reports in the "
    "available dataset. They do not necessarily represent all accidents "
    "or changes in the true national accident rate.",
    8.35, 2.45, 3.8, 2.8,
    accent=GOLD,
    body_size=15
)


# ============================================================
# 19. SPATIAL ANALYSIS VISUAL
# ============================================================

slide = new_slide(
    "Spatial Analysis",
    "Mapping the distribution of reported crash records"
)

add_image_if_found(
    slide,
    [MAPS_DIR, FIGURES_DIR, REPORTS_DIR],
    ["map", "spatial", "heat", "hotspot", "location"],
    0.9, 1.8, 7.2, 4.7
)

add_card(
    slide,
    "Spatial interpretation",
    "Mapped concentrations show where reports are present in the "
    "available dataset. They should not be interpreted as a complete "
    "national ranking of road danger.",
    8.45, 2.4, 3.7, 2.8,
    accent=GOLD,
    body_size=15
)


# ============================================================
# 20. SYSTEM ARCHITECTURE
# ============================================================

slide = new_slide("System Architecture")

architecture_steps = [
    ("DATA SOURCES", "Crash reports\nOSM roads\nContextual datasets"),
    ("PREPARATION", "Cleaning\nValidation\nTransformation"),
    ("ANALYSIS", "EDA\nSpatial integration\nFeature engineering"),
    ("MODELLING", "Road intensity\nMonthly forecasting"),
    ("DASHBOARD", "Streamlit\nMaps\nInteractive outputs"),
]

for i, (heading, body) in enumerate(architecture_steps):
    x = 0.45 + i * 2.58
    add_card(
        slide, heading, body,
        x, 2.35, 2.25, 2.35,
        accent=TEAL if i % 2 == 0 else GOLD,
        body_size=15
    )

    if i < len(architecture_steps) - 1:
        add_text(
            slide, "→",
            x + 2.25, 3.1, 0.3, 0.5,
            size=23, color=GOLD,
            align=PP_ALIGN.CENTER
        )


# ============================================================
# 21. ROAD NETWORK INTEGRATION
# ============================================================

slide = new_slide("Road-Network Integration")

add_metric_card(
    slide, "Matched road segments", "4,305",
    "Segments in the historical crash-intensity dataset",
    1.0, 2.0, 3.2
)

add_metric_card(
    slide, "Road-network lines", "~230,963",
    "Approximate number of road lines inspected",
    5.05, 2.0, 3.2
)

add_metric_card(
    slide, "Integration", "Spatial",
    "Crash reports matched to road segments",
    9.1, 2.0, 3.2
)

add_text(
    slide,
    "The matching process creates an analytical dataset connecting "
    "reported crash information with selected road-network attributes.",
    1.1, 4.6, 11.1, 0.9,
    size=18, color=LIGHT_TEAL,
    align=PP_ALIGN.CENTER
)


# ============================================================
# 22. ROAD MODEL FEATURES
# ============================================================

slide = new_slide("Road-Segment Model Features")

add_bullets(slide, [
    "road_class – category describing the type of road.",
    "oneway – whether the road is designated as one-way.",
    "bridge – bridge attribute from the road-network data.",
    "tunnel – tunnel attribute from the road-network data.",
    "maxspeed_numeric – numeric representation of the available speed attribute.",
    "segment_length_m – length of the road segment in metres.",
], size=19)


# ============================================================
# 23. ROAD MODEL TARGET
# ============================================================

slide = new_slide("Historical Crash-Intensity Classification")

add_bullets(slide, [
    "The target represents historical reported-crash intensity on matched road segments.",
    "The model learns patterns from the available road attributes and historical intensity labels.",
    "The output is a classification category, not a calibrated probability of a future crash.",
    "A road segment with fewer reports is not necessarily safe; it may have limited reporting.",
    "The classifier is experimental and must be interpreted alongside its validation results.",
], size=18)


# ============================================================
# 24. ROAD MODEL CONFIGURATION
# ============================================================

slide = new_slide("Road-Intensity Model Development")

add_card(
    slide, "Selected model",
    "Extra Trees Classifier",
    0.85, 2.0, 3.6, 2.0,
    accent=TEAL, body_size=21
)

add_card(
    slide, "Model configuration",
    "600 trees\nMaximum features: 0.8\nMinimum samples per leaf: 3\nClass weighting: balanced",
    4.85, 2.0, 3.6, 2.5,
    accent=GOLD, body_size=16
)

add_card(
    slide, "Input pipeline",
    "Categorical encoding and numerical feature processing through a "
    "scikit-learn preprocessing pipeline.",
    8.85, 2.0, 3.6, 2.5,
    accent=LIGHT_TEAL, body_size=15
)


# ============================================================
# 25. ROAD MODEL RANDOM-SPLIT RESULTS
# ============================================================

slide = new_slide(
    "Road Model Evaluation",
    "Random-split test performance"
)

add_metric_card(
    slide, "Accuracy",
    f"{road_accuracy * 100:.2f}%",
    "Correct predictions in the test split",
    1.0, 2.0, 3.2
)

add_metric_card(
    slide, "Macro F1",
    f"{road_macro_f1 * 100:.2f}%",
    "Average class-level F1 performance",
    5.05, 2.0, 3.2
)

add_card(
    slide,
    "Important interpretation",
    "These results describe performance under the random-split "
    "evaluation. They do not demonstrate equivalent performance "
    "in unseen geographical areas.",
    9.1, 2.0, 3.2, 2.7,
    accent=GOLD,
    body_size=14
)


# ============================================================
# 26. GEOGRAPHICAL VALIDATION
# ============================================================

slide = new_slide(
    "Geographical Validation",
    "Testing performance across geographical groups"
)

add_metric_card(
    slide, "Geographical Macro F1",
    f"{geo_macro_f1 * 100:.2f}%",
    "Performance under geographical grouping",
    1.0, 2.0, 3.5
)

add_card(
    slide,
    "What this reveals",
    "The substantial reduction from random-split performance indicates "
    "weak generalisation to geographically separated groups.",
    5.0, 2.0, 3.4, 2.5,
    accent=RED,
    body_size=16
)

add_card(
    slide,
    "Research implication",
    "Random splits can overstate how well a model transfers to new "
    "locations. Geographic validation is therefore essential.",
    8.85, 2.0, 3.5, 2.5,
    accent=GOLD,
    body_size=15
)


# ============================================================
# 27. MONTHLY FORECASTING
# ============================================================

slide = new_slide("Monthly Reported-Crash Forecasting")

add_bullets(slide, [
    "The forecasting task models monthly counts of reported crash records.",
    "A Ridge Regression model with StandardScaler was used.",
    "The model uses 13 engineered input features.",
    "The forecasting process uses historical information to estimate later monthly counts.",
    "The available crash history ends on 12 July 2023, so July 2023 is a partial month.",
], size=18)


# ============================================================
# 28. FORECAST MODEL RESULTS
# ============================================================

slide = new_slide(
    "Monthly Forecast Model Evaluation",
    "Holdout evaluation results"
)

add_metric_card(
    slide, "MAE",
    f"{forecast_mae:.2f}",
    "Mean absolute error in reported records",
    0.55, 2.0, 2.8
)

add_metric_card(
    slide, "RMSE",
    f"{forecast_rmse:.2f}",
    "Root mean squared error",
    3.65, 2.0, 2.8
)

add_metric_card(
    slide, "R²",
    f"{forecast_r2:.3f}",
    "Coefficient of determination",
    6.75, 2.0, 2.8
)

add_metric_card(
    slide, "WAPE",
    f"{forecast_wape:.2f}%",
    "Weighted absolute percentage error",
    9.85, 2.0, 2.8
)

add_text(
    slide,
    f"Cross-validation mean MAE: {forecast_cv_mae:.2f} reported records.",
    1.0, 4.65, 11.2, 0.6,
    size=19, color=LIGHT_TEAL,
    align=PP_ALIGN.CENTER
)


# ============================================================
# 29. FORECAST INTERPRETATION
# ============================================================

slide = new_slide("Forecast Interpretation and Uncertainty")

add_bullets(slide, [
    "The model estimates future monthly reported-crash counts from historical patterns.",
    "The R² result indicates limited explanatory performance on the holdout data.",
    "Forecasts beyond the observed period are extrapolations, not verified future outcomes.",
    "Recursive forecasting can compound errors as the forecast horizon increases.",
    "The output should support exploratory planning rather than be treated as a guaranteed prediction.",
], size=18)


# ============================================================
# 30. STREAMLIT DASHBOARD
# ============================================================

slide = new_slide("Interactive Dashboard")

add_bullets(slide, [
    "Built using Streamlit and Python.",
    "Connects prepared datasets, model outputs and visualisations.",
    "Provides interactive filters and exploration tools.",
    "Presents temporal, geographical and model-based information.",
    "Designed to make the analytical workflow accessible through one interface.",
], size=18)


# ============================================================
# 31. DASHBOARD PAGES
# ============================================================

slide = new_slide("Dashboard Modules")

modules = [
    ("Executive Overview", "Summary indicators and project overview"),
    ("Accident Explorer", "Explore reported crash records"),
    ("Interactive Maps", "Geographical visualisation"),
    ("Hotspot Intelligence", "Explore concentrations of reports"),
    ("Machine Learning", "Model outputs and evaluation"),
    ("Monthly Forecast", "Explore monthly forecast estimates"),
    ("Data & Methodology", "Sources, preparation and limitations"),
    ("Road Risk Predictor", "Experimental historical intensity classification"),
]

for i, (heading, body) in enumerate(modules):
    col = i % 2
    row = i // 2
    x = 0.85 + col * 6.0
    y = 1.75 + row * 1.2

    add_card(
        slide, heading, body,
        x, y, 5.45, 0.95,
        accent=TEAL if i % 2 == 0 else GOLD,
        body_size=12
    )


# ============================================================
# 32. DASHBOARD VISUALS
# ============================================================

slide = new_slide(
    "Dashboard Demonstration",
    "Insert screenshots from the running Streamlit application"
)

add_image_if_found(
    slide,
    [OUTPUT_DIR, BASE_DIR / "dashboard"],
    ["dashboard", "overview", "screenshot"],
    0.8, 1.85, 5.7, 4.5
)

add_image_if_found(
    slide,
    [OUTPUT_DIR, BASE_DIR / "dashboard"],
    ["forecast", "predictor", "risk"],
    6.85, 1.85, 5.7, 4.5
)


# ============================================================
# 33. ETHICS AND LIMITATIONS
# ============================================================

slide = new_slide("Ethical Considerations and Limitations")

add_bullets(slide, [
    "The project uses secondary datasets and does not involve direct participant data collection.",
    "Crowdsourced reports may be incomplete, unevenly distributed or affected by reporting behaviour.",
    "The available crash records are not a complete national accident register.",
    "OpenStreetMap attributes may be incomplete or change over time.",
    "Geographical validation indicates weak transfer of the road classifier to separated areas.",
    "Forecast outputs are uncertain and should not be treated as official accident predictions.",
], size=17)


# ============================================================
# 34. CONCLUSION AND RECOMMENDATIONS
# ============================================================

slide = new_slide("Conclusion and Recommendations")

add_bullets(slide, [
    "The project developed an integrated workflow for reported crash data exploration and road-network analysis.",
    "A road-segment classifier was implemented, but geographical validation revealed weak generalisation.",
    "A monthly forecasting model was developed, with measurable but limited holdout performance.",
    "The Streamlit dashboard brings the project's analytical outputs into an interactive interface.",
    "Future work should use more complete official crash records and broader geographical coverage.",
    "Further modelling should prioritise geographically separated validation and improved external data.",
], size=17)


# ============================================================
# 35. REFERENCES AND QUESTIONS
# ============================================================

slide = new_slide("References and Data Sources")

add_bullets(slide, [
    "Ma3Route – crowdsourced road incident reports used in the project.",
    "OpenStreetMap – road-network geometry and attribute data.",
    "Kenya National Bureau of Statistics – contextual aggregate statistics.",
    "Rainfall dataset – contextual monthly rainfall information.",
    "Python, pandas, GeoPandas and scikit-learn – data processing and modelling.",
    "Streamlit and Plotly – interactive dashboard and visualisation.",
], size=16)

slide = new_slide(background=DARK_BLUE)

add_text(
    slide,
    "THANK YOU",
    1.0, 2.2, 11.3, 1.0,
    size=42, bold=True, color=WHITE,
    align=PP_ALIGN.CENTER
)

add_text(
    slide,
    "Questions and Discussion",
    1.0, 3.55, 11.3, 0.65,
    size=25, color=GOLD,
    align=PP_ALIGN.CENTER
)

add_text(
    slide,
    "AI-Powered Road Accident Prediction and Risk Mapping System for Kenya",
    1.0, 4.55, 11.3, 0.65,
    size=16, color=LIGHT_TEAL,
    align=PP_ALIGN.CENTER
)


# ============================================================
# 36. SAVE PRESENTATION
# ============================================================

prs.save(PRESENTATION_PATH)

print("\n" + "=" * 65)
print("POWERPOINT PRESENTATION CREATED SUCCESSFULLY")
print("=" * 65)
print(f"Slides created: {len(prs.slides)}")
print(f"Saved to: {PRESENTATION_PATH}")
print("=" * 65)
