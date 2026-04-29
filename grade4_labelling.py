from pathlib import Path

from IPython.display import Image, display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(".")
DATA1 = ROOT / "Data 1"
DATA2 = ROOT / "Data 2"
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

# These are the same train folders used in Chapter 3. The run selection
# itself was motivated earlier in Chapter 2.

RUNS = [
    DATA2 / "2024-12-10 10-00-00 (1)",
    DATA2 / "2024-12-10 12-00-00 (1)",
]

SEGMENT_LEN = 5000          # 10 seconds * 500 Hz
ROUTE_THRESHOLD_M = 30      # keep infrastructure points this close to route
LABEL_THRESHOLD_M = 40      # label segment if this close to kept point

INFRA_FILES = { # Data 1 for category labels and coordinates
    "Bridge": "converted_coordinates_Resultat_Bridge.csv",
    "Rail-joint": "converted_coordinates_Resultat_RailJoint.csv",
    "Turnout": "converted_coordinates_Turnout.csv",
}


def load_col(path): #Load a one-column CSV file and clean non-numeric values.
    s = pd.read_csv(path, header=None).iloc[:, 0]
    return pd.to_numeric(s, errors="coerce").dropna().reset_index(drop=True)


def load_gps(run): #Load latitude and longitude for one selected train run.
    lat = load_col(run / "GPS.latitude.csv")
    lon = load_col(run / "GPS.longitude.csv")
    n = min(len(lat), len(lon))

    gps = pd.DataFrame({
        "Latitude": lat.iloc[:n].to_numpy(),
        "Longitude": lon.iloc[:n].to_numpy(),
    })
    gps = gps[(gps["Latitude"] != 0) & (gps["Longitude"] != 0)]
    return gps.reset_index(drop=True)


def load_infrastructure(): #Load bridges, rail joints, and turnouts from Data 1 into one table.
    parts = []
    for label, filename in INFRA_FILES.items():
        df = pd.read_csv(DATA1 / filename)
        df.columns = df.columns.str.strip()
        df = df[["Latitude", "Longitude"]].copy()
        df["Latitude"] = pd.to_numeric(df["Latitude"], errors="coerce")
        df["Longitude"] = pd.to_numeric(df["Longitude"], errors="coerce")
        df = df.dropna()
        df = df[(df["Latitude"] != 0) & (df["Longitude"] != 0)]
        df["Category"] = label
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def to_xy_meters(df, lat0): #Convert latitude/longitude to approximate local meter coordinates.
    x = 6371000 * np.deg2rad(df["Longitude"].to_numpy()) * np.cos(np.deg2rad(lat0))
    y = 6371000 * np.deg2rad(df["Latitude"].to_numpy())
    return x, y


def min_distance_to_route(points, route): #Find each point's shortest distance to a GPS route or GPS window.
    if len(points) == 0:
        return np.array([])
    if len(route) == 0:
        return np.full(len(points), np.inf)

    lat0 = np.mean(np.r_[points["Latitude"].to_numpy(), route["Latitude"].to_numpy()])
    px, py = to_xy_meters(points, lat0)
    rx, ry = to_xy_meters(route, lat0)

    distances = []
    for x, y in zip(px, py):
        d = np.sqrt((rx - x) ** 2 + (ry - y) ** 2)
        distances.append(float(np.min(d)))
    return np.array(distances)


def count_rows(path): #Count vibration samples without loading the large vibration CSV into RAM.
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return sum(1 for line in f if line.strip())


# ---------------------------------------------------------------------------
# 1. Load infrastructure points from Data 1
# ---------------------------------------------------------------------------
# The main pipeline starts here. Everything above this point defines settings
# and helper functions; everything below produces the Grade 4 outputs.
infra = load_infrastructure()

# ---------------------------------------------------------------------------
# 2. Build one selected GPS route from the two chosen Data 2 folders
# ---------------------------------------------------------------------------
route_parts = []
for run in RUNS:
    gps = load_gps(run)
    gps["Run"] = run.name
    route_parts.append(gps)

# Combine GPS from the two selected runs into one route used for filtering
# infrastructure points.
route = pd.concat(route_parts, ignore_index=True)
route.to_csv(OUT / "selected_route_gps.csv", index=False)

# ---------------------------------------------------------------------------
# 3. Keep only infrastructure points that are close to the travelled GPS route
# ---------------------------------------------------------------------------
# For each infrastructure point, compute how close it is to the selected route.
# Points farther away are likely on nearby tracks and are removed for Grade 4.
infra["MinDistToRoute_m"] = min_distance_to_route(infra, route)
travelled = infra[infra["MinDistToRoute_m"] <= ROUTE_THRESHOLD_M].reset_index(drop=True)
travelled.to_csv(OUT / "filtered_travelled_infrastructure.csv", index=False)

# ---------------------------------------------------------------------------
# 4. Label every 10 second vibration segment
#
# The GPS and vibration files have different sampling rates. We therefore map a
# vibration segment to a GPS window by progress through the same run. If that
# GPS window passes close to a travelled infrastructure point, the segment gets
# that category. Otherwise it is labelled "other".
# ---------------------------------------------------------------------------
labels = []
segment_id = 0

for run in RUNS:
    gps = load_gps(run)

    # Count both vibration channels and use the shorter one, so every segment
    # has data from both sensors.
    vibration_rows = min(
        count_rows(run / "CH1_ACCEL1Z1.csv"),
        count_rows(run / "CH2_ACCEL1Z2.csv"),
    )
    num_segments = vibration_rows // SEGMENT_LEN

    for i in range(num_segments):
        # Convert segment number to a matching slice of the GPS route.
        gps_start = int(i / num_segments * len(gps))
        gps_end = int((i + 1) / num_segments * len(gps))
        gps_window = gps.iloc[gps_start:max(gps_start + 1, gps_end)]

        # Find the nearest travelled infrastructure point to this GPS window.
        distances = min_distance_to_route(travelled, gps_window)
        if len(distances) > 0 and np.min(distances) <= LABEL_THRESHOLD_M:
            nearest_idx = int(np.argmin(distances))
            label = travelled.iloc[nearest_idx]["Category"]
            nearest_dist = distances[nearest_idx]
        else:
            label = "other"
            nearest_dist = np.nan

        labels.append({
            "segment_id": segment_id,
            "run": run.name,
            "segment_in_run": i,
            "vibration_start_sample": i * SEGMENT_LEN,
            "vibration_end_sample": (i + 1) * SEGMENT_LEN - 1,
            "label": label,
            "nearest_event_distance_m": nearest_dist,
        })
        segment_id += 1

# Convert all segment dictionaries into a table. This CSV is the main Grade 4
# result because it gives every vibration segment a categorical label.
labels_df = pd.DataFrame(labels)
labels_df.to_csv(OUT / "vibration_segment_labels.csv", index=False)
label_counts = labels_df["label"].value_counts()
label_counts.to_csv(OUT / "label_summary.csv")

# ---------------------------------------------------------------------------
# 5. Save a simple route plot for the report/demo
# ---------------------------------------------------------------------------
# The figure below is only the travelled infrastructure map. The label counts
# are saved as CSV, but the label bar chart is intentionally not plotted in this
# hand-in notebook.
plt.figure(figsize=(10, 8))
plt.plot(route["Longitude"], route["Latitude"], color="black", linewidth=1, label="Selected GPS route")

colors = {"Bridge": "red", "Rail-joint": "blue", "Turnout": "green"}
for category, group in travelled.groupby("Category"):
    plt.scatter(
        group["Longitude"],
        group["Latitude"],
        s=35,
        color=colors.get(category, "orange"),
        label=f"Travelled {category}",
    )

plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title("Grade 4: Travelled Infrastructure Points")
plt.legend()
plt.tight_layout()
map_path = OUT / "travelled_infrastructure_map.png"
plt.savefig(map_path, dpi=200)
display(Image(filename=str(map_path)))
plt.close()


print("Travelled infrastructure points:")
print(travelled["Category"].value_counts())
print("\nVibration segment labels:")
print(label_counts)
print(f"\nSaved outputs in {OUT}")
print("Saved visual: travelled_infrastructure_map.png")

