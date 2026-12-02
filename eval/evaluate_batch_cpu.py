import gymnasium as gym
import numpy as np
from collections import defaultdict
from mani_skill.utils.wrappers import CPUGymWrapper
from mani_skill.utils import common
import torch
from eval.eval_utils import *
import wandb

def cpu_make_env(env_id, env_kwargs = dict()):
    def thunk():
        env = gym.make(env_id, reconfiguration_freq=1, **env_kwargs)
        env = CPUGymWrapper(env, ignore_terminations=True, record_metrics=True)
        # add any other wrappers here
        return env
    return thunk

def evaluate(policy,env_id,obs_mode,control_mode,obs_transformer,epoch,exp_name,logdir,eval_episode_max_steps,device,use_wandb,save_vids):
    num_eps = 100
    seeds = [0,25,50,75]
    final_metrics = None
    for seed in seeds:
        print("evaluating for seed:",seed)
        metrics =  evaluate_base(policy,env_id,obs_mode,control_mode,obs_transformer,epoch,exp_name,logdir,eval_episode_max_steps,device,seed=seed)
        if final_metrics is None: final_metrics = metrics
        else:
            for k,v in metrics.items():
                final_metrics[k]+=v

    print("Final Metrics:")
    for k,v in final_metrics.items():
        print(k,":",v)
        if(use_wandb): wandb.log({f"eval/{k}":v},step=epoch)
    return final_metrics
    
    
def evaluate_base(policy,env_id,obs_mode,control_mode,obs_transformer,epoch,exp_name,logdir,eval_episode_max_steps,device,seed=0):
    policy.eval()
    env_id = env_id
    num_eval_envs = 25
    env_kwargs = dict(obs_mode="state_dict+rgb", 
            control_mode=f"pd_{control_mode}",
            max_episode_steps=eval_episode_max_steps,
            )
    
    vector_cls = gym.vector.SyncVectorEnv if num_eval_envs == 1 else lambda x : gym.vector.AsyncVectorEnv(x, context="forkserver")
    eval_envs = vector_cls([cpu_make_env(env_id, env_kwargs) for _ in range(num_eval_envs)])

    eval_metrics = defaultdict(list)

    metrics = {"success" : 0} 
    metrics.update(eval_failure_bucketing[env_id]["metric_schema"]())

    obs, _ = eval_envs.reset(seed = seed)

    obs_list = [[common.index_dict_array(obs, i,inplace=False)] for i in range(num_eval_envs)]
    episode_success = [False for i in range(num_eval_envs)] #Proxy for terminated since ignore_terminated=True
    for _ in range(400):
        #print(_)
        with torch.no_grad():
            obs = obs_transformer.transform_env_obs(obs)
           
            state_data = torch.tensor(obs["state_observation"]).float().to(device)
            
            # Obs - h,w,c
            if obs_mode=="rgb":
                img_obs = obs["image_observation"]
                img_obs = (torch.tensor(img_obs).float()/255.).permute(0,3,1,2).to(device)
                action = policy.sample_action(
                            {"image_observation" : img_obs,
                            "state_observation" : state_data}
                        ).cpu().numpy()

            else:
                action = policy.sample_action(
                    {"state_observation" : state_data}
                ).cpu().numpy()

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
            # print(type(info))
            # print(info.keys())
            for k, v in info["episode"].items():
                eval_metrics[k].append(v)
            break
            

    for ep_id in range(num_eval_envs):
        if episode_success[ep_id]: 
            label = "success"
            metrics[label]+=1
        else:
            label, meta = eval_failure_bucketing[env_id]["bucketing_function"]([obs for obs in obs_list[ep_id]])
            if label in metrics: metrics[label]+=1
            else: metrics[label] = 1
            

    # for k in eval_metrics.keys():
    #     print(f"{k}_mean: {torch.mean(torch.stack(eval_metrics[k])).item()}")
    #     wandb.log({f"eval/{k}_mean": torch.mean(torch.stack(eval_metrics[k])).item()},step=epoch)

    #print("Printing Failure Buckets:")
    #wandb.log(metrics,step=epoch)
    # for k,v in metrics.items():
    #     print(k,":",v)
        #wandb.log({f"eval/{k}":v},step=epoch)
    return metrics

#evaluate_cpu(policy,env_id,obs_mode,control_mode,obs_transformer,epoch,None,None,eval_episode_max_steps=200)



