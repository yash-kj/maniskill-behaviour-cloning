from data.dataset import prepare_dataset
from utils import get_state_obs_dim,get_image_obs_dim,get_flattened_env_state_obs,get_concatenated_env_image_obs, ObservationTransformer
import numpy as np
from models import BCPolicy,FlowMatchingPolicy

import gymnasium as gym
import mani_skill.envs
import torch

from tqdm import tqdm
import math
from torch.utils.data import DataLoader

import wandb
from pathlib import Path
import os

from typing import Literal

seed = 1
env_id = "PickCube-v1"
demo_style = "motionplanning"
obs_mode = "rgb"
control_mode = "ee_delta_pos"

training_alg : Literal["vanilaa-bc","flow-matching"] = "vanilla-bc"

#Flow Matching Params
chunk_size = 10
action_horizon = 10
num_steps = 10

#Training Parameters
learning_rate = 0.001 #1e-4 #0.001
batch_size = 256
epochs = 500

eval_every = 30
gpu_eval = False
batched_eval = True
eval_episode_max_steps = 100

#MLP Parameters
hidden_layer_dim = 1024
num_hidden_layers = 2

### Vision Model Parameters
use_resnet = False 
use_pretrained = False
freeze_backbone_weights = False
custom_backbone_lr : None | float = 1e-5
use_spatial_softmax = False
num_channels = 128#[128,256,512]
embedding_dim = 64 #64
num_conv_blocks = 3

def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

if __name__ == "__main__":

    config = {"seed": seed,
            "env_id": env_id,
            "demo_style": demo_style,
            "obs_mode": obs_mode,
            "control_mode": control_mode,
            "training_alg": training_alg,
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "hidden_layer_dim": hidden_layer_dim,
            "num_hidden_layers": num_hidden_layers,
            "use_resnet": use_resnet,
            "use_pretrained": use_pretrained,
            "freeze_backbone_weights" : freeze_backbone_weights,
            "custom_backbone_lr" : custom_backbone_lr,
            "num_channels": num_channels,
            "embedding_dim": embedding_dim,
            "num_conv_blocks": num_conv_blocks}
    
    set_seed(seed)
    exp_name = f"{env_id}_obs_mode_{obs_mode}_control_mode_{control_mode}"
    if use_resnet: 
        exp_name += f"_use_resnet{use_resnet}_pretrained{use_pretrained}"
        if(custom_backbone_lr is not None): exp_name+= f"_custom_backbone_lr_{custom_backbone_lr}"
        if(freeze_backbone_weights) : exp_name+= f"_freeze_backbone_weights_{freeze_backbone_weights}"
        if(use_spatial_softmax): exp_name+= f"_use_spatial_softmax_{use_spatial_softmax}"

    logdir = Path(f"runs/{exp_name}")
    checkpoint_dir = logdir/"checkpoints"
    os.makedirs(logdir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)

    wandb.init(
            project= "ManiSkill_BC",
            config = config, 
            name=exp_name
        )

    dset = prepare_dataset(env_id,demo_style,obs_mode,control_mode)
    if torch.backends.mps.is_available(): device = torch.device("mps")
    elif torch.cuda.is_available(): device = torch.device("cuda")
    else: device = torch.device("cpu")

    print(f"Using device {device}")

    gpu_eval = torch.cuda.is_available() and gpu_eval
    if gpu_eval: from eval.evaluate_gpu import evaluate
    elif batched_eval: from eval.evaluate_batch_cpu import evaluate
    else:  from eval.evaluate import evaluate

    if gpu_eval:
        env = gym.make(
                env_id, # there are more tasks e.g. "PushCube-v1", "PegInsertionSide-v1", ...
                num_envs=1,
                obs_mode=obs_mode, # there is also "state_dict", "rgbd", ...
                sim_backend="physx_cuda",
                control_mode=f"pd_{control_mode}", # there is also "pd_joint_delta_pos", ...
            )
    else:
        env = gym.make(
                env_id, # there are more tasks e.g. "PushCube-v1", "PegInsertionSide-v1", ...
                num_envs=1,
                obs_mode=obs_mode, # there is also "state_dict", "rgbd", ...
                control_mode=f"pd_{control_mode}", # there is also "pd_joint_delta_pos", ...
            )

    obs_kwargs = {"state" : {"observation_dim" : get_state_obs_dim(env)}}

    if obs_mode == "rgb":
        if use_resnet and use_pretrained:
            assert((custom_backbone_lr is not None and not freeze_backbone_weights) or (custom_backbone_lr is None and freeze_backbone_weights)), f"Got custom_backbone_lr {custom_backbone_lr} and freeze_backbone_weights {freeze_backbone_weights}"
        obs_kwargs["vision"] = get_image_obs_dim(env)
        obs_kwargs["vision"].update({
                "resnet" : use_resnet,
                "pretrained" : use_pretrained,
                "freeze_backbone_weights" : freeze_backbone_weights,
                "num_channels" : num_channels,
                "embedding_dim" : embedding_dim,
                "num_conv_blocks" : num_conv_blocks,
                "use_spatial_softmax" : use_spatial_softmax
            }
        )

    action_dim = env.action_space.shape[0] #Syntax might be different for non-continuous control tasks but we're not concerned with that here
    obs_transformer = ObservationTransformer(env, gpu_eval=gpu_eval,batched_eval=batched_eval)
    

    if training_alg=="flow-matching":
        from deployment_wrappers import FlowMatchingDeploymentWrapper
        policy = FlowMatchingPolicy(action_dim,hidden_layer_dim,num_hidden_layers,obs_mode,obs_kwargs,chunk_size).to(device)
        eval_policy = FlowMatchingDeploymentWrapper(policy,chunk_size,action_horizon,num_steps)
    else:
        policy = BCPolicy(action_dim,hidden_layer_dim,num_hidden_layers,obs_mode,obs_kwargs).to(device)
        eval_policy = policy
    
    if obs_mode == "rgb" and use_pretrained and custom_backbone_lr:
        optimizer = torch.optim.Adam([{'params': policy.vision_encoder[0].parameters(), 'lr': custom_backbone_lr},
         {'params': policy.vision_encoder[1].parameters()},
         {'params': policy.policy_head.parameters()}], lr=learning_rate)
    else: optimizer = torch.optim.Adam(policy.parameters(),lr = learning_rate)

    dataloader = DataLoader(
            dset,
            batch_size=batch_size,
            shuffle=True,
            drop_last=True
        )

    losses = []
    env.close()
    # import time
    # t0 = time.time()
    # evaluate(policy,env_id,obs_mode,control_mode,obs_transformer,0,exp_name,logdir,eval_episode_max_steps,device)
    # print("Time taken:", time.time()-t0)
    for epoch in range(epochs):
        #break
        print(f"Epoch {epoch}")
        epoch_loss = 0.0
        steps=0
        for i, batch in tqdm(enumerate(dataloader),total=math.ceil(len(dset)/batch_size)):
            batch = {k : v.to(device) for k,v in batch.items()}
            optimizer.zero_grad()
            # targets = batch["action"]
            # output = policy(batch)
            # assert(output.shape == targets.shape), f"output shape {output.shape} | targets shape {targets.shape}"

            # loss = torch.nn.functional.mse_loss(output,targets)
            loss = policy.compute_loss(batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            steps+=1

        if((epoch+1)%eval_every==0 or epoch==0):
            print("Saving Checkpoint...")
            torch.save({
                'epoch': epoch,
                'model_state_dict': policy.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
            }, checkpoint_dir/f"chkpt.pt")
            print(f"Evaluating at epoch {epoch}")
            evaluate(eval_policy,env_id,obs_mode,control_mode,obs_transformer,epoch,exp_name,logdir,eval_episode_max_steps,device)
            eval_policy = eval_policy.to(device)
            eval_policy.train()

            

        #print(epoch_loss/steps)
        losses.append(epoch_loss/steps)
        wandb.log({"train/train_loss" : epoch_loss/steps}, step = epoch)

    print("Saving Checkpoint...")
    torch.save({
        'epoch': epoch,
        'model_state_dict': policy.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }, checkpoint_dir/f"chkpt.pt")


            

