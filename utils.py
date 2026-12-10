import subprocess
from typing import Literal
import os
from pathlib import Path
from mani_skill.utils.io_utils import load_json
import numpy as np
import h5py
import gymnasium as gym
import torch
#from data.dataset import MSkillBCDataset

rl_only_ids = ['PokeCube-v1']
env_ids = ['AnymalC-Reach-v1', 'DrawTriangle-v1', 'LiftPegUpright-v1', 'PegInsertionSide-v1', 'PickCube-v1', 'PlugCharger-v1', 'PullCube-v1', 'PullCubeTool-v1', 'PushCube-v1', 'PushT-v1', 'RollBall-v1', 'StackCube-v1', 'StackPyramid-v1', 'TwoRobotPickCube-v1', 'TwoRobotStackCube-v1']
control_modes = ["joint_pos","joint_vel", "joint_delta_pos","ee_delta_pos","ee_delta_pose"]

DemoStyle = Literal["motionplanning","teleop"]
ObsMode = Literal["state_dict","rgb"]
ControlMode = Literal["joint_pos","joint_vel", "joint_delta_pos","ee_delta_pos","ee_delta_pose"]
PolicyType = Literal["vanilaa-bc","flow-matching"]

def get_nested_array_from_dict(data, returns, exclusions = None, dict_dtype = dict):
    if type(data)==dict_dtype:
        for key in data:
            if exclusions is not None and key not in exclusions:
                get_nested_array_from_dict(data[key],returns,exclusions=exclusions,dict_dtype = dict_dtype)
            elif exclusions is None: get_nested_array_from_dict(data[key],returns,dict_dtype = dict_dtype)
    else:
        returns.append(data)

def get_flattened_state_obs(obs : dict):
    sensor_data_keys = ['sensor_param', 'sensor_data']
    traj_state_data = []
    get_nested_array_from_dict(obs, traj_state_data, exclusions=sensor_data_keys)

    traj_state_data = [x if x.ndim==2 
                        else np.expand_dims(x,axis=-1) if x.ndim==1 
                        else x 
                        for x in traj_state_data]

    return np.concatenate(traj_state_data,axis=-1)

def get_concatenated_image_obs(obs:dict):
    traj_img_data = []
    get_nested_array_from_dict(obs["sensor_data"], traj_img_data)
    traj_img_data = np.concatenate(traj_img_data,axis=-1)

    return traj_img_data


# loads h5 data into memory for faster access
def load_h5_data(data):
    out = dict()
    for k in data.keys():
        if isinstance(data[k], h5py.Dataset):
            out[k] = data[k][:]
        else:
            out[k] = load_h5_data(data[k])
    return out

def get_state_obs_dim(env : gym.Env):
    sensor_data_keys = ['sensor_param', 'sensor_data']
    obs_dims = []
    get_nested_array_from_dict(env.observation_space,obs_dims,exclusions=sensor_data_keys,dict_dtype=gym.spaces.dict.Dict)
    return sum([obs_dim.shape[-1] for obs_dim in obs_dims])

def get_image_obs_dim(env : gym.Env):
    cameras = [v["rgb"] for k,v in env.observation_space["sensor_data"].items()]
    num_channels = sum([cam.shape[-1] for cam in cameras])
    camera_dim = cameras[0].shape[1]

    return {
        "input_num_channels" : num_channels,
        "image_dimension" : camera_dim
    }

def get_flattened_env_state_obs(obs_dict : dict):
    sensor_data_keys = ['sensor_param', 'sensor_data']
    dict_base_arrays = []
    get_nested_array_from_dict(obs_dict,dict_base_arrays,exclusions=sensor_data_keys)
    # dict_base_arrays = [x if len(x.shape)==2 
    #                     else x.unsqueeze(0) if len(x.shape)==1 
    #                     else x 
    #                     for x in dict_base_arrays ]
    # return torch.concat(dict_base_arrays,dim=1)
    #print(dict_base_arrays)
    dict_base_arrays = [x if type(x)==np.ndarray
                            else np.expand_dims(np.array(x),axis=0)
                            for x in dict_base_arrays ]
    return np.concatenate(dict_base_arrays)

def get_concatenated_env_image_obs(obs_dict : dict):
    dict_base_arrays = []
    get_nested_array_from_dict(obs_dict["sensor_data"],dict_base_arrays)
    return np.concatenate(dict_base_arrays,axis=-1)

class ObservationTransformer:
    def __init__(self, env, gpu_eval : bool = False, batched_eval : bool = False):
        sensor_data_keys = ['sensor_param', 'sensor_data']
        self.gpu_eval = gpu_eval
        self.batched_eval = batched_eval
        
        obs, _ = env.reset()
        dict_paths = self._get_dict_paths(obs,dict_dtype=type(obs))
        self.state_paths = [i for i in dict_paths if "sensor_param" not in i and "sensor_data" not in i]
        self.img_paths = [i for i in dict_paths if "sensor_data" in i]
        
    def transform_env_obs(self,obs):
        if self.gpu_eval:
            if(len(self.img_paths)!=0):
                return {"state_observation" : self._get_flattened_env_state_obs_gpu(obs),
                        "image_observation" : self._get_concatenated_env_image_obs_gpu(obs)}
            else: 
                return {"state_observation" : self._get_flattened_env_state_obs_gpu(obs)}
        elif self.batched_eval:
            if(len(self.img_paths)!=0):
                return {"state_observation" : self._get_flattened_env_state_obs_batch_cpu(obs),
                        "image_observation" : self._get_concatenated_env_image_obs_batch_cpu(obs)}
            else: 
                return {"state_observation" : self._get_flattened_env_state_obs_batch_cpu(obs)}
        else:
            if(len(self.img_paths)!=0):
                return {"state_observation" : self._get_flattened_env_state_obs(obs),
                        "image_observation" : self._get_concatenated_env_image_obs(obs)}
            else: 
                return {"state_observation" : self._get_flattened_env_state_obs(obs)}

    def _get_flattened_env_state_obs(self,obs):
        concat_arr = []
        for path in self.state_paths:
            curr = obs
            for key in path:
                curr = curr[key]
            concat_arr.append(curr)

        concat_arr = [x if type(x)==np.ndarray
                    else np.expand_dims(np.array(x),axis=0)
                    for x in concat_arr ]
        
        return np.concatenate(concat_arr,axis=-1)

    def _get_concatenated_env_image_obs(self,obs):
            concat_arr = []
            for path in self.img_paths:
                curr = obs
                for key in path:
                    curr = curr[key]
                concat_arr.append(curr)
            
            return np.concatenate(concat_arr,axis=-1)
    def _get_flattened_env_state_obs_gpu(self,obs):
        concat_arr = []
        for path in self.state_paths:
            curr = obs
            for key in path:
                curr = curr[key]
            concat_arr.append(curr)

        concat_arr = [x if len(x.shape)==2 
                    else torch.unsqueeze(x,dim=-1)
                    for x in concat_arr ]
        
        return torch.cat(concat_arr,dim=-1)

    def _get_concatenated_env_image_obs_gpu(self,obs):
        concat_arr = []
        for path in self.img_paths:
            curr = obs
            for key in path:
                curr = curr[key]
            concat_arr.append(curr)
        
        return torch.cat(concat_arr,dim=-1)

    def _get_flattened_env_state_obs_batch_cpu(self,obs):
        concat_arr = []
        for path in self.state_paths:
            curr = obs
            for key in path:
                curr = curr[key]
            concat_arr.append(curr)

        concat_arr = [x if x.ndim==2 
                    else np.expand_dims(x,axis=-1)
                    for x in concat_arr]
        
        return np.concatenate(concat_arr,axis=-1)

    def _get_concatenated_env_image_obs_batch_cpu(self,obs):
        concat_arr = []
        for path in self.img_paths:
            curr = obs
            for key in path:
                curr = curr[key]
            concat_arr.append(curr)
        
        return np.concatenate(concat_arr,axis=-1)

    def _get_dict_paths(self,data, dict_dtype = dict):
        if type(data)!=dict_dtype:
            return [[]]
        else:
            vals = []
            for key in data.keys():
                res = self._get_dict_paths(data[key])
                for child in res:
                    app = [key] + child
                    vals.append(app)
        return vals


def download_demo(env_id : str):
    cmd = ['python', 
           '-m', 
           'mani_skill.utils.download_demo', 
           env_id]

    subprocess.run(cmd)

def verify_replay_path(env_id : str, demo_style : DemoStyle = 'motionplanning'):
    demo_path = Path(f"~/.maniskill/demos/{env_id}").expanduser()
    if not demo_path.exists():
        raise ValueError(f"dataset not found for env_id = {env_id}")

    demo_style_path = demo_path/demo_style
    if not demo_style_path.exists():
        raise ValueError(f"demonstration data not found for env_id = {env_id}, demo_style = {demo_style}")

    source_demo_path = demo_path/demo_style/"trajectory.json"
    if not source_demo_path.exists():
        raise ValueError(f"Source demo json data not found for env_id = {env_id}, demo_style = {demo_style}")



def replay_demo(env_id : str, 
                demo_style : DemoStyle = 'motionplanning', 
                obs_mode : ObsMode = 'state_dict',
                control_mode : ControlMode = "ee_delta_pos",
                num_envs : int = 10,
                count : int | None = None):

    traj_path = Path(f"~/.maniskill/demos/{env_id}/{demo_style}/trajectory.h5").expanduser()
    
    cmd = ['python' , '-m', 'mani_skill.trajectory.replay_trajectory',
    '--traj-path', traj_path,
    '--obs-mode', obs_mode,
    '--target-control-mode', f"pd_{control_mode}",
    '--num-envs', str(num_envs),
    '--sim-backend', 'physx_cpu',
    '--use-first-env-state', '--save-traj'
    ]
    if count is not None: cmd+= ['--count',str(count)]

    subprocess.run(cmd)

def prepare_full_demo_data(env_id : str, 
                demo_style : DemoStyle = 'motionplanning', 
                obs_mode : ObsMode = 'state_dict',
                control_mode : ControlMode = 'ee_delta_pos',
                replay_threshold : float = 0.7):
    
    demo_path = Path(f"~/.maniskill/demos/{env_id}").expanduser()
    if not demo_path.exists():
        print(f"Downloading demonstration data for env_id = {env_id} ...")
        download_demo(env_id)
    else: print(f"Found environment path with demos... ")

    verify_replay_path(env_id,demo_style)

    json_path = demo_path/demo_style/f"trajectory.{obs_mode}.pd_{control_mode}.physx_cpu.json"
    dataset_path = demo_path/demo_style/f"trajectory.{obs_mode}.pd_{control_mode}.physx_cpu.h5"
    if not(json_path.exists() and dataset_path.exists()):
        print(f"Replaying full dataset in obs_mode = {obs_mode}, control_mode = {control_mode}")
        replay_demo(env_id, demo_style, obs_mode,control_mode)
    else:
        ##Verify dataset count is full and not a partial replay
        source_json_path = demo_path/demo_style/f"trajectory.json"
        source_json = load_json(source_json_path)
        target_json = load_json(json_path)
        
        if (len(source_json["episodes"])!=len(target_json["episodes"])):
            print(f"Found a partially replayed dataset. Current:{len(target_json['episodes'])} | Full: {len(source_json['episodes'])}")
            if(len(source_json["episodes"])*replay_threshold <= len(target_json["episodes"])): print(f"Dataset length within the replay_threshold of {replay_threshold}. No need to Re-Replay.")
            else: 
                print(f"Found dataset size lower than replay threshold {replay_threshold}. Proceeding toward Replaying again...")
                replay_demo(env_id, demo_style, obs_mode,control_mode)
            print(f"Dataset replay done. Going ahead with dataset processing...")

        else: print(f"Full dataset found, going ahead with dataset processing...")

    return json_path,dataset_path

# def prepare_dataset(env_id : str, 
#                 demo_style : DemoStyle = 'motionplanning', 
#                 obs_mode : ObsMode = 'state_dict',
#                 control_mode : ControlMode = "ee_delta_pos"):

#     json_path,dataset_path = prepare_full_demo_data(env_id , 
#                             demo_style, 
#                             obs_mode,
#                             control_mode)
    
#     print("Preparing dataset...")
#     dataset = MSkillBCDataset(json_path, dataset_path, image_obs_present = obs_mode=='rgb')
#     return dataset

