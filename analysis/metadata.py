from pathlib import Path



def add_metadata(df):
    df = df.copy()

    paths = df["run"].apply(Path)

    df["CAR"] = paths.apply(lambda p: p.parent.name)
    df["date"] = paths.apply(lambda p: p.parent.parent.name.split("_")[0])
    df["expression"] = paths.apply(lambda p: p.parent.parent.name.split("_")[-1])

    return df