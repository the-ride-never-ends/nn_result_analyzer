import json
from pathlib import Path
import pprint
import re
import traceback


from tqdm import tqdm
import pandas as pd
import numpy as np



ROOT = Path(__file__).parent
OUTPUT_DIR = ROOT / "data" / "output"


def sheet_has_header(sheet: pd.DataFrame) -> bool:
    dtype_ = str(sheet.columns.dtype)
    match dtype_:
        case "int64" | "float64":
            return False
        case "object" | "str":
            return True
        case _:
            raise ValueError(f"Unexpected dtype for columns: {dtype_}")


def rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    for punct in [" ", ".", ",", ":", ";", "+", "-", "?", "!", ")", "(", ">", "<", "/", "\\", "*", "=", "^", "__", "___"]:
        df.columns = [str(col).lower().replace(punct, "_").strip("_").strip() for col in df.columns]
    return df

def coerce_df(df: pd.DataFrame, name: str, output_dict: dict) -> pd.DataFrame:

    match name:
        case "sheet1" | "xorfigure":
            print(f"Skipping coercion for sheet '{name}' due to known formatting issues.")
            return df

    try:
        # Deduplicate column names before processing to avoid df[col] returning a DataFrame
        if df.columns.duplicated().any():
            seen = {}
            new_cols = []
            for col in df.columns:
                if col in seen:
                    seen[col] += 1
                    new_cols.append(f"{col}_{seen[col]}")
                else:
                    seen[col] = 0
                    new_cols.append(col)
            df.columns = new_cols

        output_dict[name] = {}
        for col in df.columns:
            update_list = []
            # Coerce to a list if it errors
            if df[col].empty:
                output_dict[name][col] = []
                continue
            try:
                obj_list = df[col].astype(float).tolist()
            except (ValueError, TypeError, AttributeError) as e:
                # if "dnf" in str(e).lower():
                #     pass
                # else:
                #     print(f"Warning: Could not convert column '{col}' to float for sheet '{name}'. Coercing values individually. Error: {e}")
                obj_list = df[col].tolist()
            for obj in obj_list:
                if obj == "NaN" or pd.isna(obj):
                    obj = -100.0
                if isinstance(obj, str):
                    if obj == "dnf":
                        obj = -200.0
                    elif any(c.isalpha() for c in obj) and any(c.isdigit() for c in obj):
                        cleaned = re.sub(r'[a-zA-Z]', '', obj).strip("").strip()
                        if cleaned:
                            try:
                                obj = float(cleaned)
                            except ValueError:
                                obj = -420.0
                update_list.append(obj)
            output_dict[name][col] = update_list

    except AttributeError as e:
        print(f"AttributeError: Error converting columns to float for sheet {name}: {e}{traceback.format_exc()}")
        output_dict[name] = df.to_dict(orient="records")
    except ValueError as e:
        print(f"ValueError: Error converting columns to float for sheet {name}: {e}")
        output_dict[name] = df.to_dict(orient="records")
    return df



def main():
    INPUT_FILE = ROOT / "data" / "nn_results_vogon_poet.xlsx"

    all_sheets = pd.read_excel(INPUT_FILE, sheet_name=None)
    sheet_names = list(all_sheets.keys())

    print(f"Number of tabs in the xlsx file: {len(sheet_names)}")
    for name in sheet_names:
        print(f"Tab name: {name}")

    without_meta_sheets = []
    with_meta_sheets = []

    for name, sheet in tqdm(all_sheets.items(), desc="Processing tabs", total=len(sheet_names)):
        if str(name).startswith("Sheet"):
            without_meta_sheets.append((str(name).lower().strip().replace(" ", "_").strip(), sheet))
        else:
            with_meta_sheets.append((str(name).lower().strip().replace(" ", "_").strip(), sheet))

    output_dict = {}

    for (name_with_meta, df_with_meta), (name_without_meta, df_without_meta) in tqdm(zip(with_meta_sheets, without_meta_sheets), desc="Processing paired tabs", total=len(with_meta_sheets)):

        if sheet_has_header(df_without_meta):
            df_without_meta = rename_columns(df_without_meta)
            df_without_meta = coerce_df(df_without_meta, name_without_meta, output_dict)

            # df_without_meta.to_csv(OUTPUT_DIR / f"{name_without_meta}.csv", index=False)


        if sheet_has_header(df_with_meta):
            df_with_meta = rename_columns(df_with_meta)
            df_with_meta = coerce_df(df_with_meta, name_with_meta, output_dict)
            # df_with_meta.to_csv(OUTPUT_DIR / f"{name_with_meta}.csv", index=False)

    print("Processing complete. CSV files have been saved to the output directory.")
    # with open(OUTPUT_DIR / "output_dict.json", "w") as f:
    #     json.dump(output_dict, f, indent=4)
    print("Output dictionary has been saved to output_dict.json")

    name_dict = {}
    for sheet in output_dict.items():
        sheet_name, data_dict = sheet
        name_dict[sheet_name] = {
            "DESCRIPTION": "",
        }
        for col_name in data_dict.keys():
            print(f"sheet: {sheet_name}, column: {col_name}")
            name_dict[sheet_name].update({col_name: ""})

    print("Name dict complete")
    # with open(OUTPUT_DIR / "name_dict.json", "w") as f:
    #     json.dump(name_dict, f, indent=4)

    print("Name dictionary has been saved to name_dict.json")

    missing_in_json = set(sheet_names) - set(output_dict.keys())
    print(f"missing_in_json: {missing_in_json}")

    # print("Name dict:")
    # pprint.pprint(name_dict)

    # name_dict = {
    #     name: key for name in output_dict.keys()
    # }
    # missing_in_json: {'owt char', 'Sheet21', 'Sheet37', 'Sheet30', 'Sheet84', 
    # 'Sheet79', 'Sheet4', 'Sheet81', 'owtc 3', 'Sheet15', 'Sheet62', 'corrector owt', 
    # 'hnet 3', 'nanogpt owt', 'Sheet17', 'qkwnrom', 'Sheet27', 'Sheet88', 'nanogpt valid', 
    # 'Sheet61', 'Sheet77', 'Sheet24', 'Sheet18', 'finding phi', 'Sheet19', 'Sheet13', 'selfPredict', 
    # ' He ', 'Sheet60', 'ngpt 2', 'Sheet10', 'Sheet73', 'Sheet65', 'Sheet94', 'owt char 2', 'Sheet16', 
    # 'Sheet97', 'Sheet83', 'Sheet85', 'Sheet59', 'figure out', 'Sheet82', 'Sheet1', 'Sheet64', 'Sheet20', 
    # 'Sheet86', 'Sheet71', 'Sheet93', 'Sheet80', 'Sheet91', 'Sheet32', 'Sheet78', 'cifar coslu', 'corrector owt2', 
    # 'owtc 5', 'Sheet28', 'Sheet9', 'Sheet8', 'Sheet33', 'owtc 4', 'cifar lr 0.001', 'Sheet43', 'Sheet75', 
    # 'Sheet102', 'wnll spr', 'Sheet14', 'Sheet26', 'Sheet68', 'Sheet74', 'nanogpt trainloss', 'LR ramps', 'Sheet63', 
    # 'Sheet58', 'mf rescales', 'Sheet70', 'hungry linears', 'mf comp', 'mHC', 'DroPe', 'ssm owt', 'Sheet107', 'Sheet67', 
    # 'Sheet29', 'ssm owt1'}
    


if __name__ == "__main__":
    main()
