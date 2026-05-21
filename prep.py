import pandas as pd


def load_default_data():
    import glob

    files = glob.glob("data/*.xlsx")

    if not files:
        return pd.DataFrame()

    all_data = []

    for file in files:
        df = pd.read_excel(file)
        all_data.append(df)

    return pd.concat(all_data, ignore_index=True)


def preprocess_data(df):
    df = df.copy()

    # bersihkan nama kolom
    df.columns = [str(col).strip() for col in df.columns]

    # hapus kolom unnamed/kosong
    df = df.loc[:, ~df.columns.str.contains("^Unnamed", case=False, na=False)]

    # ambil kolom numerik saja
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()

    if len(numeric_cols) < 3:
        raise Exception("Kolom nilai numerik tidak cukup")

    # cari kolom nama
    name_col = None

    for col in df.columns:
        col_lower = str(col).lower()

        if "nama" in col_lower:
            name_col = col
            break

    # fallback kalau tidak ada kolom nama
    if name_col is None:
        non_numeric = df.select_dtypes(exclude=["number"]).columns.tolist()

        if len(non_numeric) > 0:
            name_col = non_numeric[0]
        else:
            name_col = "Nama Santri"
            df[name_col] = [f"Santri {i+1}" for i in range(len(df))]

    selected_cols = [name_col] + numeric_cols[:4]

    df = df[selected_cols].copy()

    rename_map = {
        selected_cols[0]: "Nama Santri",
        selected_cols[1]: "Nilai Koordinator",
        selected_cols[2]: "Nilai Kefasihan",
        selected_cols[3]: "Nilai Kelancaran",
    }

    if len(selected_cols) >= 5:
        rename_map[selected_cols[4]] = "Nilai Kecepatan"

    df.rename(columns=rename_map, inplace=True)

    df.dropna(inplace=True)

    return df