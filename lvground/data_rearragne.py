import pandas as pd

file_names = ['2025-11-26_13.37.03', '2025-11-26_13.40.10', '2025-11-26_13.42.27', '2025-11-26_13.45.06']

for name in file_names:
    p_name = 'P_' + name + '.csv'
    r_name = 'R_' + name + '.csv'

    p_csv = pd.read_csv(p_name)
    r_csv = pd.read_csv(r_name).drop(columns='Time(s)')
    # print(r_csv.head())

    all_csv = pd.concat([p_csv, r_csv], axis=1)
    # print(all_csv.head())

    all_csv.to_csv('merged_' + name + '.csv', index=False)