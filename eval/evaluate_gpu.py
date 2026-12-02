import imageio.v2 as imageio
import gymnasium as gym
import numpy as np
from collections import defaultdict
from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv
import torch
import os
import wandb
from mani_skill.utils import common
from eval.eval_utils import *


def evaluate(policy,env_id,obs_mode,control_mode,obs_transformer,epoch,exp_name,logdir,eval_episode_max_steps,device,use_wandb,save_vids):
    policy.eval()
    env_id = env_id
    env_kwargs = dict(obs_mode="state_dict+rgb", 
            control_mode=f"pd_{control_mode}",
            render_mode = "rgb_array",
            max_episode_steps=eval_episode_max_steps,
            )
    num_eval_envs = 100
    
    eval_envs = gym.make(env_id, num_envs=num_eval_envs, reconfiguration_freq=1, **env_kwargs)
    eval_envs = ManiSkillVectorEnv(eval_envs, ignore_terminations=True, record_metrics=True)
    

    eval_metrics = defaultdict(list)

    metrics = {"success" : 0} 
    metrics.update(eval_failure_bucketing[env_id]["metric_schema"]())

    obs, _ = eval_envs.reset(seed = 0)

    obs_list = [[common.index_dict_array(obs, i,inplace=False)] for i in range(num_eval_envs)]
    episode_success = [False for i in range(num_eval_envs)] #Proxy for terminated since ignore_terminated=True
    #print(f"Episode {ep_num+1}")
    for _ in range(400):
        #print(_)
        with torch.no_grad():
            obs = obs_transformer.transform_env_obs(obs)
           
            state_data = obs["state_observation"].float()
            
            # Obs - h,w,c
            if obs_mode=="rgb":
                img_obs = obs["image_observation"]
                img_obs = (img_obs.float()/255.).permute(0,3,1,2)
                action = policy.sample_action(
                            {"image_observation" : img_obs,
                            "state_observation" : state_data}
                        )

            else:
                action = policy.sample_action(
                    {"state_observation" : state_data}
                )

        obs, rew, terminated, truncated, info = eval_envs.step(action)
        
        for ep_id in range(num_eval_envs):
            try:
                if(not(episode_success[ep_id] or truncated[ep_id])): 
                    obs_list[ep_id].append(common.index_dict_array(obs, ep_id,inplace=False))
            except:
                print(episode_success[ep_id] , truncated[ep_id])
                raise ValueError
            episode_success[ep_id] = episode_success[ep_id] or info["success"][ep_id]

        if truncated.any():
            for k, v in info["final_info"]["episode"].items():
                eval_metrics[k].append(v.float())
            break
            

    for ep_id in range(num_eval_envs):
        if episode_success[ep_id]: 
            label = "success"
            metrics[label]+=1
        else:
            label, meta = eval_failure_bucketing[env_id]["bucketing_function"]([common.to_numpy(obs) for obs in obs_list[ep_id]])
            if label in metrics: metrics[label]+=1
            else: metrics[label] = 1
            

    for k in eval_metrics.keys():
        print(f"{k}_mean: {torch.mean(torch.stack(eval_metrics[k])).item()}")
        if(use_wandb):wandb.log({f"eval/{k}_mean": torch.mean(torch.stack(eval_metrics[k])).item()},step=epoch)

    print("Printing Failure Buckets:")
    #wandb.log(metrics,step=epoch)
    for k,v in metrics.items():
        print(k,":",v)
        if(use_wandb):wandb.log({f"eval/{k}":v},step=epoch)

