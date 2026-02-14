
import os
import json
import numpy as np
import torch as th
from transformers import set_seed
from src.utils import dist_util, logger
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

from args_utils import *
from model_utils import create_model_and_diffusion
from args_utils import create_argparser, args_to_dict, model_and_diffusion_defaults
from tokenizer_utils import create_tokenizer
import dataloader_utils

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
    training_args['out_dir'] = args.out_dir
    training_args['num_samples'] = args.num_samples if args.num_samples > 0 else 50
    training_args['val_txt_path'] = args.val_txt_path
    training_args['top_p'] = args.top_p
    training_args['sequence_len_src'] = args.sequence_len_src
    training_args['sequence_len'] = args.sequence_len
    training_args['seed'] = args.seed
    training_args['use_ddim'] = False # FORCE DDPM
    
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

    logger.log(f"DDPM Short Run: {args.num_samples} samples, {args.diffusion_steps} steps.")
    
    all_samples_stabilization = []
    samples_processed = 0
    pad_id = tokenizer.pad_token_id if hasattr(tokenizer, 'pad_token_id') else tokenizer.get_vocab()['<pad>']

    while samples_processed < args.num_samples:
        batch, _ = next(val_dataloader)
        curr_batch_size = batch['input_ids'].shape[0]
        model_kwargs = {key:item.to(device) for key, item in batch.items() if 'decoder' not in key}
        model_kwargs['output_attentions'] = True

        sample_shape = (curr_batch_size, args.sequence_len, model.input_transformers.shared.weight.shape[1])
        iterator = diffusion.p_sample_loop_progressive(**{
            'model': model,
            'shape': sample_shape,
            'clip_denoised': args.clip_denoised,
            'model_kwargs': model_kwargs,
            'progress': True,
            'top_p': args.top_p,
            'decoder_inputs': batch['decoder_input_ids'].to(device)
        })
        
        batch_step_token_ids = []
        for step_sample in iterator:
            with th.no_grad():
                logits = model.get_logits(step_sample['pred_xstart'])
                batch_step_token_ids.append(th.argmax(logits, dim=-1).cpu().numpy())

        total_steps = len(batch_step_token_ids)
        T = total_steps
        final_batch_token_ids = batch_step_token_ids[-1]

        for b in range(curr_batch_size):
            if samples_processed >= args.num_samples: break
            sample_final_ids = final_batch_token_ids[b]
            sample_steps = np.zeros(args.sequence_len)
            for pos in range(args.sequence_len):
                final_val = sample_final_ids[pos]
                stable_step = T - 1
                for step in range(T - 2, -1, -1):
                    if batch_step_token_ids[step][b, pos] == final_val:
                        stable_step = step
                    else: break
                sample_steps[pos] = stable_step
            
            valid_steps = sample_steps[sample_final_ids != pad_id]
            all_samples_stabilization.extend(valid_steps.tolist())
            samples_processed += 1

    all_samples_stabilization = np.array(all_samples_stabilization)
    metrics = {
        "solver": "DDPM",
        "num_samples": samples_processed,
        "total_tokens": len(all_samples_stabilization),
        "avg_easy": float(np.mean(all_samples_stabilization[all_samples_stabilization < T/3])) if any(all_samples_stabilization < T/3) else 0,
        "avg_medium": float(np.mean(all_samples_stabilization[(all_samples_stabilization >= T/3) & (all_samples_stabilization < 2*T/3)])) if any((all_samples_stabilization >= T/3) & (all_samples_stabilization < 2*T/3)) else 0,
        "avg_difficult": float(np.mean(all_samples_stabilization[all_samples_stabilization >= 2*T/3])) if any(all_samples_stabilization >= 2*T/3) else 0,
        "count_easy": int(np.sum(all_samples_stabilization < T/3)),
        "count_medium": int(np.sum((all_samples_stabilization >= T/3) & (all_samples_stabilization < 2*T/3))),
        "count_difficult": int(np.sum(all_samples_stabilization >= 2*T/3))
    }
    
    with open(os.path.join(args.out_dir, "stabilization_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    plt.figure(figsize=(10, 6))
    plt.hist(all_samples_stabilization, bins=T, range=(0, T), alpha=0.7, color='orange', edgecolor='black')
    plt.title(f"DDPM Stabilization (T={T}, Batch=50)")
    plt.savefig(os.path.join(args.out_dir, "distribution.png"))
    print(f"Results saved in {args.out_dir}")

def read_training_args(config_path):
    with open(config_path, "r", encoding='utf-8') as f:
        return json.load(f)

if __name__ == "__main__":
    main()
