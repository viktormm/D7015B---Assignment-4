import tkinter as tk
from tkinter import filedialog
import json
import os

# Hide the root Tk window
root = tk.Tk()
root.withdraw()

# Define file keys
files = {
    "latitude": None,
    "longitude": None,
    "vibration1": None,
    "vibration2": None,
    "speed": None
}

def select_file(key):
    file_path = filedialog.askopenfilename(
        title=f"Select {key.capitalize()} File",
        filetypes=[("CSV Files", "*.csv")]
    )
    if file_path:
        files[key] = file_path
        print(f"{key.capitalize()} file selected: {file_path}")
    else:
        print(f"{key.capitalize()} file not selected.")

# Select each file
select_file("latitude")
select_file("longitude")
select_file("vibration1")
select_file("vibration2")
select_file("speed")

# Save to JSON in the same directory as this script
script_dir = os.path.dirname(os.path.abspath(__file__))
json_path = os.path.join(script_dir, "file_paths.json")
with open(json_path, "w") as f:
    json.dump(files, f, indent=4)

print(f"File paths saved to {json_path}")