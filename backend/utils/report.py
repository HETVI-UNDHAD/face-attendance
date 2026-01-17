import pandas as pd
from db import get_attendance_by_date

def generate_daily_report(date_str, output_path):
    rows = get_attendance_by_date(date_str)
    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    return output_path
