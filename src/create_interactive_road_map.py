
from pathlib import Path
import geopandas as gpd
import folium
from folium.plugins import Fullscreen
import html

# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    ROOT / "data" / "processed" /
    "road_segments_historical_crash_intensity.gpkg"
)

OUTPUT_FOLDER = ROOT / "outputs" / "maps"
OUTPUT_FILE = OUTPUT_FOLDER / "road_segment_crash_intensity_map.html"

OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("INTERACTIVE ROAD SEGMENT CRASH-INTENSITY MAP")
print("=" * 70)

# ============================================================
# 2. LOAD GEOGRAPHICAL DATA
# ============================================================

print("\nLoading mapped road segments...")

gdf = gpd.read_file(INPUT_FILE)

print("Records loaded:", len(gdf))
print("Original CRS:", gdf.crs)

if gdf.empty:
    raise ValueError("The geographical dataset is empty.")

if gdf.crs is None:
    raise ValueError("The dataset has no coordinate reference system.")

required_columns = [
    "osm_id",
    "reported_crash_count",
    "road_class",
    "segment_length_m",
    "name"
]

missing = [
    col for col in required_columns
    if col not in gdf.columns
]

if missing:
    raise ValueError(f"Missing columns: {missing}")

# Convert coordinates to WGS84 for Folium.
gdf = gdf.to_crs(epsg=4326)

gdf["reported_crash_count"] = (
    gdf["reported_crash_count"].fillna(0).astype(int)
)

# ============================================================
# 3. DEFINE HISTORICAL REPORT-INTENSITY CATEGORIES
# ============================================================

def classify_intensity(count):

    if count <= 1:
        return "1 report"

    elif count <= 5:
        return "2–5 reports"

    elif count <= 20:
        return "6–20 reports"

    else:
        return "More than 20 reports"


def get_colour(category):

    colours = {
        "1 report": "#16A34A",
        "2–5 reports": "#EAB308",
        "6–20 reports": "#F97316",
        "More than 20 reports": "#DC2626"
    }

    return colours.get(category, "#64748B")


gdf["map_category"] = (
    gdf["reported_crash_count"].apply(classify_intensity)
)

gdf["map_colour"] = (
    gdf["map_category"].apply(get_colour)
)

# ============================================================
# 4. DETERMINE MAP CENTRE
# ============================================================

bounds = gdf.total_bounds

min_lon, min_lat, max_lon, max_lat = bounds

centre_lat = (min_lat + max_lat) / 2
centre_lon = (min_lon + max_lon) / 2

print("\nMap centre:", centre_lat, centre_lon)
print("Geographical bounds:", bounds)

# ============================================================
# 5. CREATE BASE MAP
# ============================================================

road_map = folium.Map(
    location=[centre_lat, centre_lon],
    zoom_start=11,
    tiles="OpenStreetMap",
    control_scale=True
)

# ============================================================
# 6. PREPARE INTERACTIVE TOOLTIP
# ============================================================

tooltip = folium.GeoJsonTooltip(
    fields=[
        "osm_id",
        "name",
        "road_class",
        "reported_crash_count",
        "map_category",
        "segment_length_m"
    ],
    aliases=[
        "OSM Road ID:",
        "Road Name:",
        "Road Class:",
        "Historical Reports:",
        "Report Category:",
        "Segment Length (m):"
    ],
    localize=True,
    sticky=True,
    labels=True
)

# ============================================================
# 7. PREPARE POPUP INFORMATION
# ============================================================

def popup_html(properties):

    road_name = properties.get("name")

    if road_name is None or str(road_name) == "nan":
        road_name = "Unnamed road segment"

    road_name = html.escape(str(road_name))

    road_class = html.escape(
        str(properties.get("road_class", "Unknown"))
    )

    osm_id = html.escape(str(properties.get("osm_id", "")))

    count = int(properties.get("reported_crash_count", 0))

    category = html.escape(
        str(properties.get("map_category", "Unknown"))
    )

    length = properties.get("segment_length_m", 0)

    try:
        length = f"{float(length):,.2f}"
    except (ValueError, TypeError):
        length = "Unavailable"

    return f"""
    <div style="font-family:Arial; width:240px;">
        <h4 style="color:#10243A; margin-bottom:8px;">
            {road_name}
        </h4>

        <hr>

        <b>OSM ID:</b> {osm_id}<br><br>

        <b>Road class:</b> {road_class}<br><br>

        <b>Historical reported crashes:</b>
        <span style="color:#DC2626; font-weight:bold;">
            {count:,}
        </span><br><br>

        <b>Report intensity:</b> {category}<br><br>

        <b>Segment length:</b> {length} m

        <hr>

        <small>
        Historical crowdsourced reports.
        Not a calibrated accident probability.
        </small>
    </div>
    """


# ============================================================
# 8. ADD ROAD NETWORK TO MAP
# ============================================================

print("\nAdding road segments to interactive map...")

def style_function(feature):

    properties = feature["properties"]

    category = properties.get("map_category", "1 report")

    count = properties.get("reported_crash_count", 0)

    return {
        "color": get_colour(category),
        "weight": 2 if count <= 5 else 3,
        "opacity": 0.85
    }


def highlight_function(feature):

    return {
        "weight": 6,
        "opacity": 1
    }


road_layer = folium.GeoJson(
    gdf,
    name="Historical Road Report Intensity",
    style_function=style_function,
    highlight_function=highlight_function,
    tooltip=tooltip,
    popup=folium.GeoJsonPopup(
        fields=["osm_id"],
        aliases=["Road ID:"],
        labels=True
    )
)

road_layer.add_to(road_map)

# ============================================================
# 9. ADD MAP LEGEND
# ============================================================

legend_html = """
<div style="
position: fixed;
bottom: 35px;
left: 35px;
z-index: 9999;
background-color: white;
padding: 15px;
border: 2px solid #CBD5E1;
border-radius: 8px;
font-size: 13px;
box-shadow: 0 2px 8px rgba(0,0,0,0.15);
">

<h4 style="margin-top:0;color:#10243A;">
Historical Report Intensity
</h4>

<p>
<span style="color:#16A34A;">&#9632;</span>
1 report
</p>

<p>
<span style="color:#EAB308;">&#9632;</span>
2–5 reports
</p>

<p>
<span style="color:#F97316;">&#9632;</span>
6–20 reports
</p>

<p>
<span style="color:#DC2626;">&#9632;</span>
More than 20 reports
</p>

<hr>

<small>
Based on matched historical
Ma3Route reports, 2012–2023.
</small>

</div>
"""

road_map.get_root().html.add_child(
    folium.Element(legend_html)
)

# ============================================================
# 10. ADD TITLE
# ============================================================

title_html = """
<div style="
position: fixed;
top: 12px;
left: 50%;
transform: translateX(-50%);
z-index: 9999;
background: #10243A;
color: white;
padding: 12px 22px;
border-radius: 7px;
font-family: Arial;
font-size: 17px;
font-weight: bold;
box-shadow: 0 2px 8px rgba(0,0,0,0.25);
">
KENYA ROAD ACCIDENT REPORT INTENSITY MAP
</div>
"""

road_map.get_root().html.add_child(
    folium.Element(title_html)
)

# ============================================================
# 11. ADD MAP CONTROLS
# ============================================================

folium.LayerControl(
    collapsed=False
).add_to(road_map)

Fullscreen(
    position="topright"
).add_to(road_map)

# Fit the map to the road network extent.
road_map.fit_bounds([
    [min_lat, min_lon],
    [max_lat, max_lon]
])

# ============================================================
# 12. SAVE INTERACTIVE MAP
# ============================================================

print("\nSaving interactive map...")

road_map.save(str(OUTPUT_FILE))

# ============================================================
# 13. FINAL VALIDATION
# ============================================================

print("\n" + "=" * 70)
print("MAP GENERATION COMPLETED")
print("=" * 70)

print("Mapped road segments:", len(gdf))
print(
    "Total historical reports:",
    gdf["reported_crash_count"].sum()
)

print("\nIntensity distribution:")

print(
    gdf["map_category"].value_counts().to_string()
)

print("\nOUTPUT:")
print(OUTPUT_FILE)

print("\nSUCCESS: INTERACTIVE MAP CREATED.")
