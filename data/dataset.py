
import h5py
import numpy as np
from torch.utils.data import Dataset
from tqdm import tqdm
import torch

from mani_skill.utils.io_utils import load_json
from mani_skill.utils import common
from utils import *

# def get_nested_array_from_dict(data, returns, exclusions = None):
#     if type(data)==np.ndarray:
#         if(data.ndim==1): returns.append(np.expand_dims(data,axis=-1))
#         else: returns.append(data)
#     elif type(data)==dict:
#         for key in data:
#             if exclusions is not None and key not in exclusions:
#                 get_nested_array_from_dict(data[key],returns,exclusions=exclusions)

# def get_nested_array_from_dict(data, returns, exclusions = None, dict_dtype = dict):
#     if type(data)==dict_dtype:
#         for key in data:
#             if exclusions is not None and key not in exclusions:
#                 get_nested_array_from_dict(data[key],returns,exclusions=exclusions,dict_dtype = dict_dtype)
#             elif exclusions is None: get_nested_array_from_dict(data[key],returns,dict_dtype = dict_dtype)
#     else:
#         returns.append(data)



class MSkillBCDataset(Dataset):
    def __init__(self,json_path, dataset_path, image_obs_present = False):
        super().__init__()
        data = h5py.File(dataset_path, "r")
        json_data = load_json(json_path)
        episodes = json_data["episodes"]
        sensor_data_keys = ['sensor_param', 'sensor_data']
        self.image_obs_present = image_obs_present

        self.state_data = []
        self.image_data = []
        self.actions = []

        for episode_number in tqdm(range(len(episodes))):
            episode_id = episodes[episode_number]["episode_id"]
            trajectory = data[f"traj_{episode_id}"]
            trajectory = load_h5_data(trajectory)

            eps_len = len(trajectory["actions"])
            obs = common.index_dict_array(trajectory["obs"], slice(eps_len))
            
            self.state_data.append(get_flattened_state_obs(obs))

            if 'sensor_data' in obs.keys():
                self.image_data.append(get_concatenated_image_obs(obs))

            self.actions.append(trajectory["actions"])
            

        self.actions = np.vstack(self.actions)
        self.state_data = np.vstack(self.state_data)
        if(image_obs_present):
            self.image_data = np.vstack(self.image_data)
            assert(len(self.actions)==self.image_data.shape[0]),f"Mismatch between number of actions and number of image observations : {len(self.actions)} v/s {self.image_data.shape[0]}"

        assert(len(self.actions)==self.state_data.shape[0]),f"Mismatch between number of actions and number of state observations : {len(self.actions)} v/s {self.state_data.shape[0]}" 
        

        print("Printing state data shape:",self.state_data.shape)
        if(image_obs_present): print("Printing image data shape:",self.image_data.shape)
        print("Printing actions shape:",self.actions.shape)

    def __len__(self):
        return len(self.actions)

    def __getitem__(self,idx):
        state_data = torch.tensor(self.state_data[idx]).float()
        action = torch.tensor(self.actions[idx]).float()

        ret_dict = {
            "state_observation" : state_data,
            "action" : action
        }

        if(self.image_obs_present): 
            image_data = torch.tensor(self.image_data[idx]).float().permute(2,0,1)/255. #H,W,C -> C,H,W
            ret_dict.update({"image_observation" : image_data})

        return ret_dict

class MSkillBCChunkedDataset(Dataset):
    def __init__(self,json_path, dataset_path, chunk_size, image_obs_present = False):
        super().__init__()
        data = h5py.File(dataset_path, "r")
        json_data = load_json(json_path)
        episodes = json_data["episodes"]
        sensor_data_keys = ['sensor_param', 'sensor_data']
        self.image_obs_present = image_obs_present
        self.chunk_size = chunk_size

        self.state_data = []
        self.image_data = []
        self.actions = []

        start_idxs = []
        st_idx = 0
        for episode_number in tqdm(range(len(episodes))):
            episode_id = episodes[episode_number]["episode_id"]
            trajectory = data[f"traj_{episode_id}"]
            trajectory = load_h5_data(trajectory)

            eps_len = len(trajectory["actions"])
            start_idxs.append(st_idx)
            st_idx+= eps_len
            obs = common.index_dict_array(trajectory["obs"], slice(eps_len))
            
            self.state_data.append(get_flattened_state_obs(obs))

            if 'sensor_data' in obs.keys():
                self.image_data.append(get_concatenated_image_obs(obs))

            self.actions.append(trajectory["actions"])

        self.actions = np.vstack(self.actions)
        self.state_data = np.vstack(self.state_data)
        if(image_obs_present):
            self.image_data = np.vstack(self.image_data)
            assert(len(self.actions)==self.image_data.shape[0]),f"Mismatch between number of actions and number of image observations : {len(self.actions)} v/s {self.image_data.shape[0]}"

        assert(len(self.actions)==self.state_data.shape[0]),f"Mismatch between number of actions and number of state observations : {len(self.actions)} v/s {self.state_data.shape[0]}" 

        end_idxs = start_idxs[1:] + [len(self.actions)]
        self.valid_idxs = []
        for start, end in zip(start_idxs,end_idxs):
            rlim = end-self.chunk_size
            if rlim<start: continue 
            self.valid_idxs.extend(range(start,rlim+1))

        print("Printing state data shape:",self.state_data.shape)
        if(image_obs_present): print("Printing image data shape:",self.image_data.shape)
        print("Printing actions shape:",self.actions.shape)
        print("Number of valid chunks:",len(self.valid_idxs))

    def __len__(self):
        return len(self.valid_idxs)

    def __getitem__(self,idx):
        chosen_idx = self.valid_idxs[idx]
        state_data = torch.tensor(self.state_data[chosen_idx]).float()
        action = torch.tensor(self.actions[chosen_idx:chosen_idx+self.chunk_size]).float()

        ret_dict = {
            "state_observation" : state_data,
            "action" : action
        }

        if(self.image_obs_present): 
            image_data = torch.tensor(self.image_data[chosen_idx]).float().permute(2,0,1)/255. #H,W,C -> C,H,W
            ret_dict.update({"image_observation" : image_data})

        return ret_dict

def prepare_dataset(env_id : str, 
                demo_style : DemoStyle = 'motionplanning', 
                obs_mode : ObsMode = 'state_dict',
                control_mode : ControlMode = "ee_delta_pos",
                policy_type :PolicyType = "vanilla-bc",
                chunk_size : int = 1):

    json_path,dataset_path = prepare_full_demo_data(env_id , 
                            demo_style, 
                            obs_mode,
                            control_mode)
    
    print("Preparing dataset...")
    if policy_type=="vanilla-bc":
        dataset = MSkillBCDataset(json_path, dataset_path, image_obs_present = obs_mode=='rgb')
    elif policy_type=="flow-matching":
        dataset = MSkillBCChunkedDataset(json_path,dataset_path,chunk_size=chunk_size,image_obs_present= obs_mode=='rgb')
    return dataset
