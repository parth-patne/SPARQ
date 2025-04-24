import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.colors as mcolors
import random
import matplotlib as mpl
from matplotlib.lines import Line2D
from cycler import cycler
from collections import defaultdict
import seaborn as sns
import json

# Set publication-quality defaults
plt.style.use('seaborn-v0_8-paper')
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Computer Modern Roman'] + plt.rcParams['font.serif']
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['xtick.labelsize'] = 12
plt.rcParams['ytick.labelsize'] = 12
plt.rcParams['legend.fontsize'] = 12
plt.rcParams['figure.titlesize'] = 18

# Set a fixed random seed for reproducibility
np.random.seed(42)
random.seed(42)

# Configuration
results_dir = "results/logs"
plots_dir = "results/plots"
hardware_profile = "nvidia_a100"  # Using NVIDIA A100 CUDA as default based on user's setup

# Create a consistent color scheme for models
def get_model_colors(models):
    """Dynamically assign distinct colors for each model."""
    palette = sns.color_palette("colorblind", n_colors=len(models))
    return {m: palette[i] for i, m in enumerate(models)}

# Define model display names for cleaner plotting
def get_model_display_names():
    """Human-readable labels for models."""
    return {
        "standard_alexnet": "AlexNet",
        "dynamic_alexnet": "Dynamic AlexNet",
        "snn_standard_alexnet": "SNN AlexNet",
        "branchy_quantized_snn": "Quantized Dynamic AlexNet",
    }

# Ensure plots directory exists and clear old plots
os.makedirs(plots_dir, exist_ok=True)
for fname in os.listdir(plots_dir):
    if fname.endswith('.png'):
        try:
            os.remove(os.path.join(plots_dir, fname))
        except Exception:
            pass

# Print diagnostic information
print(f"Looking for CSV files in: {os.path.abspath(results_dir)}")
print(f"Using hardware profile: {hardware_profile}")

# Only include these 4 models for plotting
INCLUDE_MODELS = [
    "standard_alexnet",           # AlexNet
    "dynamic_alexnet",           # Dynamic AlexNet
    "snn_standard_alexnet",      # SNN AlexNet
    "branchy_quantized_snn"      # Quantized Dynamic AlexNet (BranchyQuantizedSNN)
]
print(f"Including only models: {INCLUDE_MODELS}")

# Load results from CSV files
all_results = {}
if os.path.exists(results_dir):
    files = os.listdir(results_dir)
    eval_files = [f for f in files if f.endswith('_eval.csv')]
    print(f"Found {len(eval_files)} evaluation files: {eval_files}")

    for file in eval_files:
        model_name = file.replace('_eval.csv', '')
        
        # Only include specified models
        if model_name not in INCLUDE_MODELS:
            print(f"Skipping model not in INCLUDE_MODELS: {model_name}")
            continue
        
        file_path = os.path.join(results_dir, file)

        try:
            df = pd.read_csv(file_path)
            if not df.empty:
                result_dict = df.iloc[0].to_dict()

                # Add standard deviations if available
                if len(df) > 1:
                    for col in df.columns:
                        if col not in ['model_name', 'timestamp']:
                            result_dict[f"{col}_std"] = df[col].std()

                # Try to load exit distribution data for dynamic models
                dist_file = os.path.join(results_dir, f"{model_name}_exit_dist.json")
                if os.path.exists(dist_file):
                    try:
                        with open(dist_file, 'r') as f:
                            result_dict['exit_distribution'] = json.load(f)
                    except Exception as e:
                        print(f"Error loading exit distribution: {e}")
                
                # Ensure operation_count and macs are integers if present
                for op_field in ['operation_count', 'macs']:
                    if op_field in result_dict:
                        try:
                            result_dict[op_field] = int(float(result_dict[op_field]))
                        except Exception:
                            result_dict[op_field] = 0
                all_results[model_name] = result_dict
                print(f"Loaded results for {model_name}: {result_dict}")
            else:
                print(f"Warning: CSV file is empty: {file_path}")
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
else:
    print(f"Error: Directory {results_dir} does not exist")

print(f"Visualizing models: {list(all_results.keys())}")

# Define plotting functions
def plot_inference_time(results, color_map, display_names, filename="inference_time.png"):
    """Plot inference time comparison with horizontal bars, showing device (GPU/CPU) and precision."""
    plt.figure(figsize=(10, 6))

    any_cpu = False
    models = list(results.keys())
    times = [results[m].get('inference_time', 0) * 1000 for m in models]
    errors = [results[m].get('inference_time_std', 0) * 1000 for m in models]
    display_model_names = []
    for m in models:
        result = results[m]
        label = display_names.get(m, m)
        # Precision
        if 'quant' in m or 'int8' in m:
            label += ' (INT8)'
        else:
            label += ' (FP32)'
        # SNN steps
        if 'snn' in m:
            steps = result.get('num_steps', 25)
            label += f' (T={steps})'
        # Device
        device = str(result.get('device', '')).lower()
        if 'cuda' in device or 'nvidia' in device:
            label += ' [GPU]'
        else:
            label += ' [CPU]'
            if 'quant' in m or 'int8' in m:
                any_cpu = True
        display_model_names.append(label)

    # Sort by inference time
    order = np.argsort(times)
    sorted_labels = [display_model_names[i] for i in order]
    sorted_times = [times[i] for i in order]
    sorted_errors = [errors[i] for i in order]
    sorted_models = [models[i] for i in order]

    ax = plt.gca()
    bars = ax.barh(sorted_labels, sorted_times, xerr=sorted_errors, color=[color_map.get(m, 'gray') for m in sorted_models], alpha=0.8)
    ax.set_xlabel('Inference Time (ms, lower is better)')
    ax.set_title(f'Inference Time Comparison on {hardware_profile.replace("_", " ").title()}')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Annotate bars with values
    for bar, width in zip(bars, sorted_times):
        if width > 1000:
            label = f'{width/1000:.2f} s'
        else:
            label = f'{width:.4f} ms'
        ax.text(width + width*0.02, bar.get_y() + bar.get_height()/2,
                label, va='center', fontsize=10)

    # Add caption with hardware and SNN simulation note, and device warning if needed
    caption = "All inference times measured on NVIDIA A100 GPU unless marked [CPU]. SNN AlexNet time is for PyTorch simulation (T=steps as labeled). Quantized model is native INT8 on GPU unless marked [CPU]."
    if any_cpu:
        caption += "\nWARNING: Quantized Dynamic SNN was evaluated on CPU due to GPU kernel limitations. Its timing is not directly comparable to GPU results."
    plt.figtext(0.5, 0.01, caption, ha="center", fontsize=10, style='italic')

    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, filename), dpi=300, bbox_inches='tight')
    print(f"Saved plot: {os.path.join(plots_dir, filename)}")

def plot_accuracy_vs_time(results, color_map, display_names, filename="accuracy_vs_time.png"):
    """Plot accuracy vs inference time with model names annotated."""
    plt.figure(figsize=(10, 8))
    ax = plt.gca()

    # Extract data
    models = list(results.keys())
    times = [results[m].get('inference_time', 0) * 1000 for m in models]
    accuracies = []
    for m in models:
        raw = results[m].get('accuracy', 0)
        # raw <=1.0 implies fraction, else percent
        acc_pct = raw * 100.0 if raw <= 1.0 else raw
        accuracies.append(min(acc_pct, 100.0))
    
    # Get display names
    display_model_names = [display_names.get(m, m) for m in models]

    # Plot scatter points
    for i, model in enumerate(models):
        ax.scatter(times[i], accuracies[i], s=100, 
                 color=color_map.get(model, 'blue'), 
                 edgecolor='black', linewidth=1, alpha=0.8,
                 label=display_model_names[i])
    
    # Find and plot Pareto frontier
    points = list(zip(times, accuracies))
    pareto_points = []
    
    points = sorted(points, key=lambda x: x[0])  # Sort by time
    max_accuracy = -float('inf')
    
    for point in points:
        if point[1] > max_accuracy:
            pareto_points.append(point)
            max_accuracy = point[1]
    
    if pareto_points:
        pareto_x, pareto_y = zip(*pareto_points)
        ax.plot(pareto_x, pareto_y, 'k--', alpha=0.5, label="Pareto Frontier")
    
    # Annotate points
    for i, model in enumerate(models):
        ax.annotate(display_model_names[i],
                  xy=(times[i], accuracies[i]),
                  xytext=(5, 5),
                  textcoords='offset points',
                  fontsize=10)
    
    # Formatting
    ax.set_xlabel('Inference Time (ms)', fontsize=14)
    ax.set_xscale('log')  # log scale for wide time range
    ax.set_ylabel('Accuracy (%)', fontsize=14)
    ax.set_title('Accuracy vs. Inference Time Trade-off', fontsize=16, pad=20)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # Legend
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), 
             loc='best', frameon=True, framealpha=0.9)
    
    # Add caption with simulation disclaimer
    plt.figtext(0.5, 0.01, 
                f"Higher accuracy and lower inference time are better | Hardware: {hardware_profile.replace('_', ' ').title()} | Note: SNN performance is from software simulation; neuromorphic hardware may differ.",
                ha="center", fontsize=10, style='italic')

    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, filename), dpi=300, bbox_inches='tight')
    print(f"Saved plot: {os.path.join(plots_dir, filename)}")

def plot_energy_consumption(results, color_map, display_names, filename="energy_consumption.png"):
    """Plot energy consumption (Joules) for each model."""
    plt.figure(figsize=(10, 6))
    ax = plt.gca()
    models = list(results.keys())
    energies = [results[m].get('energy', 0) * 1000 for m in models]
    labels = [display_names.get(m, m) for m in models]
    order = np.argsort(energies)
    sorted_labels = [labels[i] for i in order]
    sorted_energies = [energies[i] for i in order]
    ax.barh(sorted_labels, sorted_energies, color=[color_map.get(models[i], 'gray') for i in order], alpha=0.8)
    ax.set_xlabel('Energy (mJ)')
    ax.set_title(f'Energy Consumption Comparison on {hardware_profile.replace("_", " ").title()}')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    # Add caption with hardware and simulation note
    plt.figtext(0.5, 0.01,
                f"Hardware: {hardware_profile.replace('_', ' ').title()} | Note: SNN metrics from software simulation; neuromorphic hardware may differ.",
                ha="center", fontsize=10, style='italic')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, filename), dpi=300, bbox_inches='tight')
    print(f"Saved plot: {os.path.join(plots_dir, filename)}")

def plot_power_consumption(results, color_map, display_names, filename="power_consumption.png"):
    """Plot power consumption (Joules per sample) for each model."""
    plt.figure(figsize=(10, 6))
    ax = plt.gca()
    models = list(results.keys())
    powers = [results[m].get('power', 0) for m in models]
    labels = [display_names.get(m, m) for m in models]
    order = np.argsort(powers)
    sorted_labels = [labels[i] for i in order]
    sorted_powers = [powers[i] for i in order]
    ax.barh(sorted_labels, sorted_powers, color=[color_map.get(models[i], 'gray') for i in order], alpha=0.8)
    ax.set_xlabel('Power (Watts)')
    ax.set_title(f'Power Consumption Comparison on {hardware_profile.replace("_", " ").title()}')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    # Add caption with hardware and simulation note
    plt.figtext(0.5, 0.01,
                f"Hardware: {hardware_profile.replace('_', ' ').title()} | Note: SNN metrics from software simulation; neuromorphic hardware may differ.",
                ha="center", fontsize=10, style='italic')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, filename), dpi=300, bbox_inches='tight')
    print(f"Saved plot: {os.path.join(plots_dir, filename)}")

# Additional publication-quality plots

def plot_projected_neuromorphic_energy(results, color_map, display_names, filename="projected_neuromorphic_energy.png"):
    plt.figure(figsize=(10, 6))
    ax = plt.gca()
    models = list(results.keys())
    projected = [results[m].get('projected_neuromorphic_energy', 0) * 1000 for m in models]
    x = np.arange(len(models))
    bars = ax.bar(x, projected, color=[color_map.get(m, 'gray') for m in models])
    ax.set_yscale('log')
    ax.set_ylabel('Projected Neuromorphic Energy (mJ, log scale)')
    ax.set_xticks(x)
    ax.set_xticklabels([display_names.get(m, m) for m in models], rotation=45, ha='right')
    ax.set_title(f'Projected Neuromorphic Energy on {hardware_profile.replace("_", " ").title()}')
    # Annotate bar heights
    for bar in bars:
        h = bar.get_height()
        if h > 0:
            ax.annotate(f'{h:.2f}', xy=(bar.get_x()+bar.get_width()/2, h),
                        xytext=(0,3), textcoords='offset points', ha='center', va='bottom', fontsize=8, rotation=90)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, filename), dpi=300, bbox_inches='tight')
    print(f"Saved plot: {os.path.join(plots_dir, filename)}")

def plot_syops(results, color_map, display_names, filename="syops.png"):
    plt.figure(figsize=(10, 6))
    ax = plt.gca()
    models = list(results.keys())
    syops = [results[m].get('syops', 0) for m in models]
    x = np.arange(len(models))
    bars = ax.bar(x, syops, color=[color_map.get(m, 'tab:blue') for m in models])
    ax.set_yscale('log')
    ax.set_ylabel('SyOps (log scale)')
    ax.set_xticks(x)
    ax.set_xticklabels([display_names.get(m, m) for m in models], rotation=45, ha='right')
    ax.set_title(f'SyOps (Spike Operations) on {hardware_profile.replace("_", " ").title()}')
    for bar in bars:
        h = bar.get_height()
        if h > 0:
            ax.annotate(f'{int(h):,}', xy=(bar.get_x()+bar.get_width()/2, h),
                        xytext=(0,3), textcoords='offset points', ha='center', va='bottom', fontsize=8, rotation=90)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, filename), dpi=300, bbox_inches='tight')
    print(f"Saved plot: {os.path.join(plots_dir, filename)}")

def plot_memory_accesses(results, color_map, display_names, filename="memory_accesses.png"):
    plt.figure(figsize=(10, 6))
    ax = plt.gca()
    models = list(results.keys())
    ann_mem = [results[m].get('ann_mem_accesses', 0) for m in models]
    snn_mem = [results[m].get('snn_mem_accesses', 0) for m in models]
    x = np.arange(len(models))
    width = 0.35
    bars_ann = ax.bar(x - width/2, ann_mem, width, label='ANN/Quantized', color='tab:orange')
    bars_snn = ax.bar(x + width/2, snn_mem, width, label='SNN', color='tab:cyan')
    ax.set_yscale('log')
    ax.set_ylabel('Memory Accesses (log scale)')
    ax.set_xticks(x)
    ax.set_xticklabels([display_names.get(m, m) for m in models], rotation=45, ha='right')
    ax.set_title(f'Memory Accesses on {hardware_profile.replace("_", " ").title()}')
    ax.legend()
    for bar in list(bars_ann) + list(bars_snn):
        h = bar.get_height()
        if h > 0:
            ax.annotate(f'{int(h):,}', xy=(bar.get_x()+bar.get_width()/2, h),
                        xytext=(0,3), textcoords='offset points', ha='center', va='bottom', fontsize=8, rotation=90)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, filename), dpi=300, bbox_inches='tight')
    print(f"Saved plot: {os.path.join(plots_dir, filename)}")

def plot_operation_counts(results, color_map, display_names, filename="operation_counts.png"):
    plt.figure(figsize=(10, 6))
    ax = plt.gca()
    models = list(results.keys())
    macs = []
    acs = []
    bar_types = []
    print('DEBUG: Operation counts for each model:')
    for m in models:
        # Only treat models whose names START with 'snn_' as SNNs
        if m.startswith('snn_'):
            macs.append(0)
            # Use ac_ops for SNN models
            ac_val = results[m].get('ac_ops', 0)
            acs.append(ac_val)
            print(f"  {m}: AC={ac_val}")
            bar_types.append('AC')
        else:
            # Support both 'macs' and 'operation_count' fields
            op_val = results[m].get('macs', results[m].get('operation_count', 0))
            macs.append(op_val)
            acs.append(0)
            bar_types.append('MAC')
            print(f"  {m}: MAC={op_val}")
    labels = [display_names.get(m, m) for m in models]
    x = np.arange(len(models))
    width = 0.6
    bars = []
    for i in range(len(models)):
        if macs[i] > 0:
            b = ax.bar(x[i], macs[i], width, color=color_map.get(models[i], 'tab:green'), label='MAC' if i==0 else "")
            bars.append(b[0])
        if acs[i] > 0:
            b = ax.bar(x[i], acs[i], width, color=color_map.get(models[i], 'tab:purple'), label='AC' if i==0 else "")
            bars.append(b[0])
    ax.set_yscale('log')
    ax.set_ylabel('Operation Count (log scale)')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha='right')
    ax.set_title(f'Operation Counts on {hardware_profile.replace("_", " ").title()}')
    # Custom legend
    handles = [plt.Rectangle((0,0),1,1,color='tab:green'), plt.Rectangle((0,0),1,1,color='tab:purple')]
    ax.legend(handles, ['MAC operations (ANN/Quantized)', 'AC operations (SNN)'])
    # Annotate bar heights for visibility
    for i, bar in enumerate(bars):
        h = bar.get_height()
        if h > 0:
            ax.annotate(f'{int(h):,}', xy=(bar.get_x()+bar.get_width()/2, h),
                        xytext=(0,3), textcoords='offset points', ha='center', va='bottom', fontsize=8, rotation=90)
    # Add a caption about MAC/AC difference
    plt.figtext(0.5, 0.01,
        "MAC: Multiply-Accumulate (ANN/Quantized), AC: Accumulate only (SNN, event-driven). SNNs are measured by synaptic (spike) operations. ANN/Quantized operation counts are not directly comparable to SNN ACs.",
        ha="center", fontsize=10, style='italic')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, filename), dpi=300, bbox_inches='tight')
    print(f"Saved plot: {os.path.join(plots_dir, filename)}")

def plot_energy_measured_vs_theoretical(results, color_map, display_names, filename="energy_measured_vs_theoretical.png"):
    plt.figure(figsize=(10, 6))
    ax = plt.gca()
    models = list(results.keys())
    measured = [results[m].get('energy', 0) * 1000 for m in models]
    theoretical = []
    for m in models:
        if 'ann_theoretical_energy' in results[m]:
            theoretical.append(results[m].get('ann_theoretical_energy', 0) * 1000)
        elif 'snn_theoretical_energy' in results[m]:
            theoretical.append(results[m].get('snn_theoretical_energy', 0) * 1000)
        else:
            theoretical.append(0)
    x = np.arange(len(models))
    width = 0.35
    bars_meas = ax.bar(x - width/2, measured, width, label='Measured', color=[color_map.get(m, 'gray') for m in models])
    bars_theo = ax.bar(x + width/2, theoretical, width, label='Theoretical', color='gray', alpha=0.7)
    ax.set_yscale('log')
    ax.set_ylabel('Energy (mJ, log scale)')
    ax.set_xticks(x)
    ax.set_xticklabels([display_names.get(m, m) for m in models], rotation=45, ha='right')
    ax.set_title(f'Measured vs Theoretical Energy on {hardware_profile.replace("_", " ").title()}')
    ax.legend()
    # Annotate bar heights for clarity
    for bar in list(bars_meas) + list(bars_theo):
        h = bar.get_height()
        ax.annotate(f'{h:.2f}', xy=(bar.get_x()+bar.get_width()/2, h),
                    xytext=(0,3), textcoords='offset points', ha='center', va='bottom', fontsize=8, rotation=90)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, filename), dpi=300, bbox_inches='tight')
    print(f"Saved plot: {os.path.join(plots_dir, filename)}")

# Generate plots if results are available
if all_results:
    # Create color map and display names
    model_colors = get_model_colors(list(all_results.keys()))
    display_names = get_model_display_names()
    
    # Generate fair comparison plots
    plot_inference_time(all_results, model_colors, display_names)
    plot_accuracy_vs_time(all_results, model_colors, display_names)
    plot_energy_consumption(all_results, model_colors, display_names)
    plot_power_consumption(all_results, model_colors, display_names)
    # Additional publication plots
    plot_operation_counts(all_results, model_colors, display_names)
    plot_energy_measured_vs_theoretical(all_results, model_colors, display_names)
    plot_projected_neuromorphic_energy(all_results, model_colors, display_names)
    plot_syops(all_results, model_colors, display_names)
    plot_memory_accesses(all_results, model_colors, display_names)
    
    print(f"All plots saved to {plots_dir}")
else:
    print("No results found. Please run evaluation first.")
