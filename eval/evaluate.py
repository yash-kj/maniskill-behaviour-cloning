import imageio.v2 as imageio
import gymnasium as gym
import numpy as np
from collections import defaultdict
from mani_skill.utils.wrappers import CPUGymWrapper
import torch
import os
import wandb
from eval.eval_utils import *
from tqdm import tqdm

def evaluate(policy,env_id,obs_mode,control_mode,obs_transformer,epoch,exp_name,logdir,eval_episode_max_steps,device,use_wandb,save_vids):
    policy.eval()
    policy = policy.to("cpu")
    env_id = env_id
    env_kwargs = dict(obs_mode="state_dict+rgb", 
            control_mode=f"pd_{control_mode}",
            render_mode = "rgb_array",
            max_episode_steps=eval_episode_max_steps,
            )
    num_episodes = 100
    max_videos_per_bucket = 2
    env = gym.make(env_id, **env_kwargs)
    env = CPUGymWrapper(env, record_metrics=True)

    eval_metrics = defaultdict(list)

    metrics = {"success" : 0} 
    metrics.update(eval_failure_bucketing[env_id]["metric_schema"]())

    videos = {}

    for ep_num, episode in enumerate(tqdm(range(num_episodes), desc="Episodes")):
        obs, _ = env.reset(seed = ep_num)
        rgb_frames = []
        obs_list = [obs]
        #print(f"Episode {ep_num+1}")
        for _ in range(400):
            with torch.no_grad():
                obs = obs_transformer.transform_env_obs(obs)
                #state_data = get_flattened_env_state_obs(obs)
                state_data = torch.tensor(obs["state_observation"]).unsqueeze(0).float()
                assert(len(state_data.shape)==2),f"Expected state data with ndims==2, but got data of shape {state_data.shape}"
                assert(state_data.shape[0]==1), f"Expected state data of shape (1,action_dim) but got {state_data.shape}"
                # Obs - h,w,c
                if obs_mode=="rgb":
                    img_obs = obs["image_observation"]
                    img_obs = (torch.tensor(img_obs).float()/255.).unsqueeze(0).permute(0,3,1,2)
                    action = policy.sample_action(
                                {"image_observation" : img_obs,
                                "state_observation" : state_data}
                            ).squeeze(0).cpu().numpy()

                else:
                    action = policy.sample_action(
                        {"state_observation" : state_data}
                    ).squeeze(0).cpu().numpy()

                #action = env.action_space.sample()
            #print(action,type(action))
            obs, rew, terminated, truncated, info = env.step(action)
            if(not(terminated or truncated)): obs_list.append(obs)
            rgb_frames.append(env.render())
            
            if truncated or terminated:
                if info["success"]: 
                    label = "success"
                    metrics[label]+=1
                else:
                    label, meta = eval_failure_bucketing[env_id]["bucketing_function"](obs_list)
                    if label in metrics: metrics[label]+=1
                    else: metrics[label] = 1
                
                if label not in videos: videos[label] = [rgb_frames]
                elif len(videos[label])<max_videos_per_bucket: videos[label].append(rgb_frames)

                for k,v in info["episode"].items():
                    eval_metrics[k].append(v)
                break
        
        #print(failure_bucketing(obs_list))
        #print(info)

        #imageio.mimsave(f"videos/buck_episode{episode}.mp4",rgb_frames,fps=15)
    env.close()
    if(use_wandb):
        for k in eval_metrics.keys():
            #print(k,eval_metrics[k])
            wandb.log({f"eval/{k}_mean": np.mean(eval_metrics[k])},step=epoch)

        for k,v in metrics.items():
            wandb.log({f"eval/{k}":v},step=epoch)

    print("Printing Failure Buckets:")
    #wandb.log(metrics,step=epoch)
    for k,v in metrics.items():
        print(k,":",v)

    if(save_vids):
        print("Saving Videos...")
        for label in videos:
            video_dir = logdir/f"videos/{exp_name}/{label}/"
            os.makedirs(video_dir, exist_ok=True)
            for i, video in enumerate(videos[label]):
                imageio.mimsave(video_dir/f"{label}_epoch{epoch}_num{i}.mp4",video,fps=15)

    return metrics


