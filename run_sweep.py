
import os
import subprocess
import numpy as np
import matplotlib.pyplot as plt
import scipy.stats

steps_to_sweep = [100, 200, 500, 800, 1000, 1200, 1500, 1800, 2000]
results_entropy = []
results_max_attn = []

base_cmd = [
    "python", "inference_main.py",
    "--model_name_or_path", "ckpts/iwslt_ckpts/final63M/ema_0.9999_200000.pt",
    "--time_schedule_path", "ckpts/iwslt_ckpts/final63M/alpha_cumprod_step_180000.npy",
    "--val_txt_path", "./data/iwslt14/test",
    "--batch_size", "10",
    "--num_samples", "10",
    "--top_p", "0",
    "--sequence_len", "64",
    "--sequence_len_src", "128",
    "--src", "de",
    "--tgt", "en",
    "--config_name", "./my_local_bart",
    "--clamp", "no_clamp",
    "--seed", "10708"
]

# Ensure environment variable for Windows Gloo
env = os.environ.copy()
env["USE_LIBUV"] = "0"

for steps in steps_to_sweep:
    out_dir = f"sweep_results/steps_{steps}"
    cmd = base_cmd + ["--diffusion_steps", str(steps), "--out_dir", out_dir]
    
    print(f"--- Running inference for {steps} steps ---")
    subprocess.run(cmd, env=env, check=True)
    
    # Load the saved attention data
    npy_path = os.path.join(out_dir, "cross_attention_evolution.npy")
    if os.path.exists(npy_path):
        # cross_attentions_over_time is [Steps, T_dec, T_enc]
        data = np.load(npy_path)
        final_map = data[-1] # The last step of the reverse process
        
        # Calculate entropy and max for the final state
        # We only care about the diagonal area (roughly) or the whole map? 
        # The user wants to see how "good" the final attention is.
        ent = scipy.stats.entropy(final_map, axis=1)
        avg_ent = np.mean(ent)
        avg_max = np.mean(np.max(final_map, axis=1))
        
        results_entropy.append(avg_ent)
        results_max_attn.append(avg_max)
        print(f"Steps: {steps}, Final Entropy: {avg_ent:.4f}, Final Max Attn: {avg_max:.4f}")
    else:
        print(f"Warning: Results not found for {steps} steps")

# Plotting the Sweep Results
plt.figure(figsize=(10, 6))
plt.subplot(2, 1, 1)
plt.plot(steps_to_sweep, results_entropy, marker='o', color='blue', label='Final Avg Entropy')
plt.ylabel('Entropy (Lower is better focus)')
plt.title('Effect of Total Diffusion Steps on Final Cross-Attention')
plt.grid(True)
plt.legend()

plt.subplot(2, 1, 2)
plt.plot(steps_to_sweep, results_max_attn, marker='s', color='green', label='Final Avg Max Attn')
plt.xlabel('Total Diffusion Steps')
plt.ylabel('Max Attn (Higher is better confidence)')
plt.grid(True)
plt.legend()

plt.tight_layout()
os.makedirs("sweep_results", exist_ok=True)
plt.savefig("sweep_results/step_count_sweep_comparison.png")
print("Sweep complete. Plot saved to sweep_results/step_count_sweep_comparison.png")
