import pandas as pd

# Load the original QSNN log
infile = "snn_quantized_alexnet_eval.csv"
df = pd.read_csv(infile)

# Convert to expected format for visualize.py
# (Set missing metrics to 0 or NaN as placeholders)
out = pd.DataFrame([{
    "model_name": "snn_quantized_alexnet",
    "accuracy": df["accuracy_percent"].iloc[0] / 100.0,
    "inference_time": df["eval_duration_seconds"].iloc[0] / df["total_samples"].iloc[0],
    "macs": 0,
    "ann_mem_accesses": 0,
    "ann_theoretical_energy": 0
}])

# Overwrite the CSV in the expected format
outfile = "snn_quantized_alexnet_eval.csv"
out.to_csv(outfile, index=False)
print("QSNN eval CSV reformatted for plotting.")
