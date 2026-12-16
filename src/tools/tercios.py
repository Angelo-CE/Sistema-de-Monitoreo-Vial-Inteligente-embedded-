import pandas as pd
df = pd.read_csv("runs/32mph_2/telemetria.csv").iloc[30:]      # descartar warm-up (~30 s a 1 Hz)
n = len(df)
ini, fin = df["fps_1s"].iloc[:n//3].mean(), df["fps_1s"].iloc[2*n//3:].mean()
print(f"Primer tercio: {ini:.1f} | Último tercio: {fin:.1f} | Ratio: {100*fin/ini:.1f} %")