"""The 12 traffic prohibition sign categories (speed limit signs counted as prohibition signs)."""

CATEGORIES = [
    "No Entry",
    "No Motor Vehicles",
    "No Trucks",
    "No Buses",
    "No Motorcycles",
    "No Honking",
    "No Parking",
    "No Stopping",
    "Speed Limit",
    "No U-turn",
    "No Left Turn",
    "No Right Turn",
]

NUM_CLASSES = len(CATEGORIES)

# COCO area ranges in pixels^2, measured at the network input resolution.
SIZE_RANGES = {
    "all": (0.0, 1e10),
    "small": (0.0, 32.0**2),
    "medium": (32.0**2, 96.0**2),
    "large": (96.0**2, 1e10),
}
