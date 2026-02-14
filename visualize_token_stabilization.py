import os
import json
import numpy as np
import torch as th
import torch.distributed as dist
from transformers import set_seed
from src.utils import dist_util, logger
import matplotlib.pyplot as plt
import scipy.stats
from tqdm.auto import tqdm

from args_utils import *
from model_utils import create_model_and_diffusion
from args_utils import create_argparser, args_to_dict, model_and_diffusion_defaults
from tokenizer_utils import create_tokenizer
import dataloader_utils
from mpi4py import MPI

def main():
    args = create_argparser().parse_args()

    set_seed(args.seed)
    th.manual_seed(args.seed)
    logger.configure()

    # load configurations.
    args.checkpoint_path = os.path.split(args.model_name_or_path)[0]
    config_path = os.path.join(args.checkpoint_path, "training_args.json")
    training_args = read_training_args(config_path)
    
    # Override some args for analysis
    training_args["batch_size"] = args.batch_size if args.batch_size > 0 else 10
    training_args["diffusion_steps"] = args.diffusion_steps
    training_args['model_name_or_path'] = args.model_name_or_path
    training_args["clamp"] = args.clamp
    training_args['out_dir'] = args.out_dir if args.out_dir else "stabilization_analysis"
    training_args['num_samples'] = args.num_samples if args.num_samples > 0 else 50
    training_args['val_txt_path'] = args.val_txt_path
    training_args['top_p'] = args.top_p
    training_args['sequence_len_src'] = args.sequence_len_src
    training_args['sequence_len'] = args.sequence_len
    training_args['seed'] = args.seed
    training_args['use_ddim'] = args.use_ddim
    
    args.__dict__.update(training_args)
    args.sigma_small = True

    os.makedirs(args.out_dir, exist_ok=True)
    
    tokenizer = create_tokenizer(return_pretokenized=args.use_pretrained_tokenizer,
                                 path=f"data/{args.dataset}/",
                                 tokenizer_type='byte-level',
                                 tokenizer_ckpt=args.pretrained_tokenizer)
    
    model, diffusion = create_model_and_diffusion(
        pad_tok_id=tokenizer.pad_token_id if hasattr(tokenizer, 'pad_token_id') else tokenizer.get_vocab()['<pad>'],
        resume_checkpoint=args.resume_checkpoint, **args_to_dict(args, model_and_diffusion_defaults().keys())
    )

    if args.time_schedule_path:
        diffusion._load_time_schedule(args.time_schedule_path)
    
    model.load_state_dict(th.load(args.model_name_or_path, map_location="cpu"))
    device = th.device("cuda" if th.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    val_dataloader = dataloader_utils.get_dataloader(
        tokenizer=tokenizer,
        args=args,
        data_path=args.val_txt_path,
        batch_size=args.batch_size,
        max_seq_len=args.sequence_len,
        max_seq_len_src=args.sequence_len_src,
    )

    diffusion.rescale_timesteps = True

    logger.log(f"Sampling and analyzing stabilization for {args.num_samples} samples...")
    
    all_samples_stabilization = []
    all_samples_easy_tokens = []
    all_samples_medium_tokens = []
    all_samples_difficult_tokens = []
    
    samples_processed = 0
    
    pad_id = tokenizer.pad_token_id if hasattr(tokenizer, 'pad_token_id') else tokenizer.get_vocab()['<pad>']

    while samples_processed < args.num_samples:
        batch, _ = next(val_dataloader)
        curr_batch_size = batch['input_ids'].shape[0]
        model_kwargs = {key:item.to(device) for key, item in batch.items() if 'decoder' not in key}
        model_kwargs['output_attentions'] = True

        sample_shape = (curr_batch_size, args.sequence_len, model.input_transformers.shared.weight.shape[1])
        
        if args.use_ddim:
            loop_fn = diffusion.ddim_sample_loop_progressive
        else:
            loop_fn = diffusion.p_sample_loop_progressive

        call_args = {
            'model': model,
            'shape': sample_shape,
            'clip_denoised': args.clip_denoised,
            'denoised_fn': None,
            'model_kwargs': model_kwargs,
            'progress': True,
        }
        if not args.use_ddim:
            call_args['top_p'] = args.top_p
            call_args['decoder_inputs'] = batch['decoder_input_ids'].to(device)

        iterator = loop_fn(**call_args)
        
        batch_step_token_ids = []
        batch_cross_attns = [] # Only for the first item of the batch to save memory
        
        for i, step_sample in enumerate(iterator):
            pred_x0 = step_sample['pred_xstart']
            with th.no_grad():
                logits = model.get_logits(pred_x0)
                token_ids = th.argmax(logits, dim=-1).cpu().numpy()
                batch_step_token_ids.append(token_ids)
            
            if 'cross_attentions' in step_sample and step_sample['cross_attentions'] is not None:
                # Store cross attention for the first sample in batch for visualization
                ca = step_sample['cross_attentions'][-1][0].mean(dim=0).detach().cpu().numpy()
                batch_cross_attns.append(ca)

        total_steps = len(batch_step_token_ids)
        T = total_steps
        final_batch_token_ids = batch_step_token_ids[-1]

        for b in range(curr_batch_size):
            if samples_processed >= args.num_samples: break
            
            sample_final_ids = final_batch_token_ids[b]
            sample_steps = np.zeros(args.sequence_len)
            for pos in range(args.sequence_len):
                final_val = sample_final_ids[pos]
                stable_step = total_steps - 1
                for step in range(total_steps - 2, -1, -1):
                    if batch_step_token_ids[step][b, pos] == final_val:
                        stable_step = step
                    else:
                        break
                sample_steps[pos] = stable_step
            
            valid_mask = (sample_final_ids != pad_id)
            valid_steps = sample_steps[valid_mask]
            all_samples_stabilization.extend(valid_steps.tolist())
            
            token_strings = tokenizer.convert_ids_to_tokens(sample_final_ids)
            all_samples_easy_tokens.extend([token_strings[i] for i in range(args.sequence_len) if valid_mask[i] and sample_steps[i] < T/3])
            all_samples_medium_tokens.extend([token_strings[i] for i in range(args.sequence_len) if valid_mask[i] and T/3 <= sample_steps[i] < 2*T/3])
            all_samples_difficult_tokens.extend([token_strings[i] for i in range(args.sequence_len) if valid_mask[i] and sample_steps[i] >= 2*T/3])
            
            samples_processed += 1
        
        # Save visualization for the VERY LAST sample in the current batch
        if samples_processed <= args.num_samples:
             try:
                 import seaborn as sns
                 src_ids = batch['input_ids'][0]
                 src_tokens = tokenizer.convert_ids_to_tokens(src_ids.tolist())
                 valid_src_len = (src_ids != pad_id).sum().item()
                 src_tokens_trimmed = src_tokens[:valid_src_len]
                 
                 for vs in [1, T // 2, T]:
                     idx = vs - 1
                     if idx < len(batch_cross_attns):
                         attn_map = batch_cross_attns[idx]
                         tgt_tokens = tokenizer.convert_ids_to_tokens(batch_step_token_ids[idx][0])
                         plot_attn = attn_map[:25, :valid_src_len]
                         plot_tgt_tokens = tgt_tokens[:25]
                         plt.figure(figsize=(12, 8))
                         sns.heatmap(plot_attn, xticklabels=src_tokens_trimmed, yticklabels=plot_tgt_tokens, cmap='viridis')
                         plt.title(f'Cross-Attention Heatmap Sample (Step {vs})')
                         plt.savefig(os.path.join(args.out_dir, f"heatmap_sample_step_{vs}.png"))
                         plt.close()
             except Exception as e:
                 print(f"Heatmap failed: {e}")

    all_samples_stabilization = np.array(all_samples_stabilization)
    avg_easy = np.mean(all_samples_stabilization[all_samples_stabilization < T/3]) if any(all_samples_stabilization < T/3) else 0
    avg_medium = np.mean(all_samples_stabilization[(all_samples_stabilization >= T/3) & (all_samples_stabilization < 2*T/3)]) if any((all_samples_stabilization >= T/3) & (all_samples_stabilization < 2*T/3)) else 0
    avg_difficult = np.mean(all_samples_stabilization[all_samples_stabilization >= 2*T/3]) if any(all_samples_stabilization >= 2*T/3) else 0

    metrics = {
        "num_samples": samples_processed,
        "total_tokens": len(all_samples_stabilization),
        "avg_easy": float(avg_easy),
        "avg_medium": float(avg_medium),
        "avg_difficult": float(avg_difficult),
        "count_easy": len(all_samples_easy_tokens),
        "count_medium": len(all_samples_medium_tokens),
        "count_difficult": len(all_samples_difficult_tokens),
        "perc_easy": (len(all_samples_easy_tokens) / len(all_samples_stabilization) * 100) if len(all_samples_stabilization) > 0 else 0,
        "perc_medium": (len(all_samples_medium_tokens) / len(all_samples_stabilization) * 100) if len(all_samples_stabilization) > 0 else 0,
        "perc_difficult": (len(all_samples_difficult_tokens) / len(all_samples_stabilization) * 100) if len(all_samples_stabilization) > 0 else 0,
    }
    
    with open(os.path.join(args.out_dir, "batch_stabilization_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    plt.figure(figsize=(10, 6))
    plt.hist(all_samples_stabilization, bins=T, range=(0, T), alpha=0.7, color='skyblue', edgecolor='black')
    plt.axvline(T/3, color='red', linestyle='--', label='Easy/Medium Boundary')
    plt.axvline(2*T/3, color='orange', linestyle='--', label='Medium/Difficult Boundary')
    plt.xlabel("Stabilization Step")
    plt.ylabel("Token Count")
    plt.title(f"Distribution of Token Stabilization Steps across {samples_processed} samples")
    plt.legend()
    plt.savefig(os.path.join(args.out_dir, "global_stabilization_distribution.png"))

    print(f"Batch analysis complete. Results saved in {args.out_dir}")

def read_training_args(config_path):
    with open(config_path, "r", encoding='utf-8') as f:
        return json.load(f)

if __name__ == "__main__":
    main()
