import numpy as np

# columns after renaming (see train.py)
CAT = ["type"]
BASE_NUM = ["air_temp", "process_temp", "rpm", "torque", "tool_wear"]

# three extra columns calculated from the inputs above
EXTRA = ["temp_diff", "power", "strain"]
NUM = BASE_NUM + EXTRA


def add_features(df):
    df = df.copy()
    df["temp_diff"] = df["process_temp"] - df["air_temp"]
    df["power"] = df["torque"] * df["rpm"] * 2 * np.pi / 60
    df["strain"] = df["torque"] * df["tool_wear"]
    return df
