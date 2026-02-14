import os
import subprocess

# Ensure environment variable for Windows Gloo
env = os.environ.copy()
env["USE_LIBUV"] = "0"

steps = 1000
out_dir = "wiki_heatmap_1000"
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
cmd = base_cmd + ["--diffusion_steps", str(steps), "--out_dir", out_dir]

print(f"--- Running Wiki inference for {steps} steps ---")
subprocess.run(cmd, env=env, check=True)

print(f"Inference complete. Results saved in {out_dir}")